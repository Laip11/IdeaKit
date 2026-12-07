# IdeaKit 服务器端分阶段实施规范与共享 GPU (`vLLM`) 挂载指南

本目录存放 **Milestone 2 → Milestone 4** 的完整文件级工程实现规范与验收对照表。将规范沉淀在仓库内有两个核心作用：
1. **方便团队对照审阅**：随时打开对应 `.md` 文件即可核对每个开源方法的源码映射、算子职责、数学公式与验收红线。
2. **告别超长聊天 Prompt**：在服务器上 `git pull` 后，只需给服务器编程 Agent 发送**两行指令**指向对应 `.md` 文件即可自动完成开发与测试验收。

---

## 一、 全局路线图与当前所处位置

| 阶段 | 状态 | 核心交付物 | 规范文档 |
| :--- | :---: | :--- | :--- |
| **Milestone 0** | ✅ 已完成 | 仓库初始化、`pyproject.toml`、`configs/`、`core/` 七大核心数据与引擎契约锁定 | `docs/implementation_plan.md` |
| **Milestone 1** | ✅ 已验收 | `vllm_d` 无损绑定、`SQLiteCache`、`AsyncLLMGateway`、`UnifiedEmbeddingClient` + NumPy 几何库、`UnifiedLiteratureClient` 四重时间锁、4 类内存知识图构建器（`13/13` 单测通过） | `docs/SERVER_MILESTONES.md` |
| **Milestone 2** | 👉 **当前执行** | 5 大可插拔原子算子库 (`operators/*.py`) + 第一批 9 个真开源方法 + 2 个标准基线 + ICML'26 `Verbalized Sampling` 全局抗坍缩插件 | [`M2_PIPELINE_AND_LOOP.md`](./M2_PIPELINE_AND_LOOP.md) |
| **Milestone 3** | ⏳ 下一步 | 完善 `TreeQDEngine` (4 模式) 与 `CommunityEngine` (4 模式) + 第二批 8 个真开源方法预设（累计集齐 **19 个 `method=`**） | [`M3_TREE_AND_COMMUNITY.md`](./M3_TREE_AND_COMMUNITY.md) |
| **Milestone 4** | ⏳ 收官交付 | 全开源顶会评测套件 (`CardNormalizer` + `InnoEval` + `TreeReview/POPPER` + 双盲对称 `IdeationArena` Elo + `Vendi/Yield`) + 完整 CLI + **`0-3` 卡预留 10GB 吃满显存（如 `~0.80`）真实 `vLLM` 端到端实测** | [`M4_EVAL_CLI_AND_VLLM_LIVE.md`](./M4_EVAL_CLI_AND_VLLM_LIVE.md) |

---

## 二、 共享 GPU (`0-3` 号卡) 预留 10GB 余量最大化利用显存挂载 `vLLM` 指南

服务器环境与脚本位置：
- **Conda 环境**：`/home/laip/miniconda3/envs/vllm_d`
- **已有模型部署脚本目录**：`/home/laip/zyx/models/vllm_scripts`

### 1. 显存最大化分配公式（给卡上他人留 10GB 余量，其余尽量吃满如 `0.80+`）
- `vLLM` 的 `--gpu-memory-utilization`（脚本默认 `0.90`）按**单卡物理总显存百分比**申请。当 `0-3` 号卡上已有他人占少量显存（如 3–6GB）时，`0.90` 可能刚好差一点无法启动；**但不要保守设成 `0.50` 浪费算力**——应**给他人预留 10GB 安全余量，其余空闲显存尽量全部吃满以最大化 KV Cache 并发吞吐**！
- **精确计算公式**：
  $$\text{GPU\_MEMORY\_UTILIZATION} = \min\left(0.88,\ \frac{\text{当前空闲显存 (GB)} - 10}{\text{单卡总显存 (GB)}}\right)$$
  （例如 80GB 显卡他人仅用 4GB、空闲 76GB，留 10GB 后可用 66GB，`66 / 80 = 0.825` $\to$ 直接开 **`GPU_MEMORY_UTILIZATION=0.80` ~ `0.82`**！）
- 由于部署脚本中使用了 `GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"`，**无需修改原脚本**，直接前置环境变量启动：

```bash
# 1. 查看 0-3 号卡当前每张卡的剩余空闲显存
nvidia-smi

# 2. 激活 vllm_d 环境，按「留 10GB 余量、其余尽量吃满（如 0.80）」启动脚本
conda activate vllm_d
CUDA_VISIBLE_DEVICES=2 GPU_MEMORY_UTILIZATION=0.80 bash /home/laip/zyx/models/vllm_scripts/<挑选的LLM脚本>.sh
```

> **提示 1（上下文长度与 KV Cache）**：降低 `GPU_MEMORY_UTILIZATION` 后，若脚本默认 `--max-model-len` 设得极大（如 `131072`），KV Cache 可能会报空间不足；此时将 `MAX_MODEL_LEN=16384` 或 `32768` 一并传入即可稳定拉起（科研构思单次请求通常在 `4k–12k` tokens 内，`16384` / `32768` 完全充裕）。
>
> **提示 2（向量 Embedding 模型灵活兼容）**：
> - 若 `/home/laip/zyx/models` 下有本地 Embedding 模型（如 `bge-m3` / `Qwen3-Embedding` / `gte`），只需 `GPU_MEMORY_UTILIZATION=0.10`（约 2–3GB 显存）在 `8001` 端口启动 `--task embed`；
> - 若只想先挂**单个生成大模型脚本**不想额外开第二个 Embedding 进程，Milestone 2 会在 `UnifiedEmbeddingClient` 中内置纯本地零显存 `provider: "local_ngram"` 备用向量化器，单端口也能跑通全部 19 个方法与去重/聚类逻辑！

---

## 三、 服务器端每阶段一体化 CLI Agent Prompt（含「先报计划对齐 → 确认后再写代码」门控）

无需手动在终端敲 `git` 命令，每个阶段只需把对应这**一段完整 Prompt** 直接发给服务器 CLI Agent：它会先完成本地存档与 `git pull`，精读规范后**先输出结构化实施计划停下来等你确认**；把它的计划核对对齐后，回复一句「确认执行」即可一键完成编码、单测与本地 commit！

### 1. 当前执行 Milestone 2（直接整段复制给服务器 CLI Agent）
```text
你正在 /home/laip/zyx/ideagen/IdeaKit 仓库中开发 ideakit（统一使用 /home/laip/miniconda3/envs/vllm_d/bin/python，严禁安装或改动任何环境包）。请严格按以下「先对齐计划、确认后再编码」两步流程执行：
1. 【同步规范文档】：先检查 git status，若当前工作区有 Milestone 1 尚未提交的改动，执行 git add -A && git commit -m "feat(m1): complete backends, temporal firewall, and knowledge builders" 本地存档；随后执行 git pull --no-rebase origin main 拉取远程最新的 docs/milestones/ 规范文档（暂不 git push）。
2. 【先输出实施计划并等待确认（暂不改写业务代码！）】：完整精读刚拉取的 docs/milestones/M2_PIPELINE_AND_LOOP.md 与 docs/implementation_plan.md 以及当前仓库已有的 core/ 和 backends/ 真实代码签名，向我输出你的 Milestone 2 详细实施计划（包含：① 底层三项加固的具体改法；② 5 大算子文件各自准备实现的算子类及核心算法逻辑；③ 11 个注册方法的组装映射；④ 离线机制级单测设计），然后立即暂停并等待我确认。收到我确认指令后，再开始编写代码、运行 pytest 与 ruff 验收并本地 git commit。
```

### 2. 下一棒执行 Milestone 3（M2 验收后复制给服务器 CLI Agent）
```text
你正在 /home/laip/zyx/ideagen/IdeaKit 仓库中开发 ideakit（统一使用 /home/laip/miniconda3/envs/vllm_d/bin/python，严禁安装或改动任何环境包）。请严格按「先对齐计划、确认后再编码」流程执行：
1. 先检查 git status（如有未提交改动先本地 commit），执行 git pull --no-rebase origin main 同步最新规范文档（暂不 git push）。
2. 完整精读 docs/milestones/M3_TREE_AND_COMMUNITY.md 及现有代码库，先不要修改任何业务代码，向我输出你的 Milestone 3 详细实施计划（包含：① TreeQDEngine 四种树搜索/QD 模式的数据结构与公式还原方案；② CommunityEngine 四种学术社区图/消息传递状态机的还原方案；③ 新增 8 个方法预设与离线单测断言设计），然后暂停等待我确认。收到确认后再编码、跑通 pytest 与 ruff 并本地 git commit。
```

### 3. 收官执行 Milestone 4 + 共享 GPU 挂载真实 `vLLM` 实测（M3 验收后复制给服务器 CLI Agent）
```text
你正在 /home/laip/zyx/ideagen/IdeaKit 仓库中开发 ideakit（统一使用 /home/laip/miniconda3/envs/vllm_d/bin/python，严禁安装或改动任何环境包）。请严格按「先侦察报计划、确认后再编码与挂载实测」流程执行：
1. 先检查 git status（如有未提交改动先本地 commit），执行 git pull --no-rebase origin main 同步最新规范文档（暂不 git push）。
2. 完整精读 docs/milestones/M4_EVAL_CLI_AND_VLLM_LIVE.md，并只读执行 nvidia-smi（查看 0-3 号卡实时空闲显存）和 ls -la /home/laip/zyx/models/vllm_scripts（查看可用模型启动脚本，严禁修改原脚本）；先不要修改业务代码或启动 vLLM，向我输出你的 Milestone 4 详细实施与挂载计划（包含：① eval 三大评测模块与 CLI 命令设计；② 选定的 GPU 卡号、拟使用的 vllm_scripts 脚本名、按「预留 10GB 余量其余尽量吃满（如 0.80+）」算出的 GPU_MEMORY_UTILIZATION 数值及实测步骤），然后暂停等待我确认。收到确认后再执行编码、全套单测、真实 vLLM 端到端实测与收尾清理。
```
