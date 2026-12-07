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
| **Milestone 4** | ⏳ 收官交付 | 全开源顶会评测套件 (`CardNormalizer` + `InnoEval` + `TreeReview/POPPER` + 双盲对称 `IdeationArena` Elo + `Vendi/Yield`) + 完整 CLI + **`0-3` 卡低显存占比真实 `vLLM` 端到端实测** | [`M4_EVAL_CLI_AND_VLLM_LIVE.md`](./M4_EVAL_CLI_AND_VLLM_LIVE.md) |

---

## 二、 共享 GPU (`0-3` 号卡) 低显存占比挂载 `vLLM` 实操指南

服务器环境与脚本位置：
- **Conda 环境**：`/home/laip/miniconda3/envs/vllm_d`
- **已有模型部署脚本目录**：`/home/laip/zyx/models/vllm_scripts`

### 1. 为什么要调低 `GPU_MEMORY_UTILIZATION`（以及如何免改原脚本启动）？
- `vLLM` 的 `--gpu-memory-utilization`（脚本默认 `0.90`）是按**单卡物理总显存的百分比**申请（而非按剩余空闲显存百分比）。当 `0-3` 号卡上已有其他同学占用少量显存（例如占了 10%–20%）时，默认 `0.90` 会因 `空闲显存 < 0.90 × 总显存` 直接启动报错；调低该比例后，`vLLM` 会将「模型权重 + KV Cache」严格限制在设定阈值以内，**与卡上原有轻量任务安全共存、互不干扰**。
- 由于部署脚本中使用了环境变量回退写法 `GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"`，**无需修改 `/home/laip/zyx/models/vllm_scripts` 下的原始脚本**，直接在命令行前置环境变量即可覆盖：

```bash
# 1. 查看 0-3 号卡当前每张卡的剩余空闲显存
nvidia-smi

# 2. 激活 vllm_d 环境
conda activate vllm_d

# 3. 挑选空闲显存充裕的卡（如单卡 2 号或双卡 2,3 号），按「(计划使用显存 / 单卡总显存)」设置比例
#    例如 80GB 卡他人仅占 10GB，设 0.55（约用 44GB）还留有 26GB 安全余量：
CUDA_VISIBLE_DEVICES=2 GPU_MEMORY_UTILIZATION=0.55 bash /home/laip/zyx/models/vllm_scripts/<挑选的LLM脚本>.sh
```

> **提示 1（上下文长度与 KV Cache）**：降低 `GPU_MEMORY_UTILIZATION` 后，若脚本默认 `--max-model-len` 设得极大（如 `131072`），KV Cache 可能会报空间不足；此时将 `MAX_MODEL_LEN=16384` 或 `32768` 一并传入即可稳定拉起（科研构思单次请求通常在 `4k–12k` tokens 内，`16384` / `32768` 完全充裕）。
>
> **提示 2（向量 Embedding 模型灵活兼容）**：
> - 若 `/home/laip/zyx/models` 下有本地 Embedding 模型（如 `bge-m3` / `Qwen3-Embedding` / `gte`），只需 `GPU_MEMORY_UTILIZATION=0.10`（约 2–3GB 显存）在 `8001` 端口启动 `--task embed`；
> - 若只想先挂**单个生成大模型脚本**不想额外开第二个 Embedding 进程，Milestone 2 会在 `UnifiedEmbeddingClient` 中内置纯本地零显存 `provider: "local_ngram"` 备用向量化器，单端口也能跑通全部 19 个方法与去重/聚类逻辑！

---

## 三、 服务器端每阶段一体化 CLI Agent Prompt（连拉取代码到开发验收一步到位）

无需手动在终端敲 `git` 命令，每个阶段只需把对应这**一段完整 Prompt** 直接发给服务器上的 CLI Agent 即可自动完成「本地存档 → 拉取最新规范 → 阅读 `.md` 规范 → 编码与单测 → 本地提交汇报」全流程：

### 1. 当前执行 Milestone 2（直接整段复制给服务器 CLI Agent）
```text
你正在 /home/laip/zyx/ideagen/IdeaKit 仓库中开发 ideakit（统一使用 /home/laip/miniconda3/envs/vllm_d/bin/python，严禁安装或改动任何环境包）。请按顺序一次性完成以下步骤：
1. 先检查 git status：若当前工作区有 Milestone 1 尚未提交的改动，先执行 git add -A && git commit -m "feat(m1): complete backends, temporal firewall, and knowledge builders" 本地存档，随后执行 git pull --no-rebase origin main 拉取远程最新上传的 docs/milestones/ 规范文档（暂不 git push）。
2. 完整阅读刚拉取下来的 docs/milestones/M2_PIPELINE_AND_LOOP.md 与 docs/implementation_plan.md，严格按照规范中的所有架构加固细节、开源源码对标要求与测试标准，完成 Milestone 2（5 大原子算子库 + 11 个 Pipeline/Loop 方法预设 + Verbalized Sampling 插件）的全部代码开发、pytest 离线单测与 ruff 检查，完成后本地 git commit 并按文档末尾模板输出验收汇报。
```

### 2. 下一棒执行 Milestone 3（M2 验收后复制给服务器 CLI Agent）
```text
你正在 /home/laip/zyx/ideagen/IdeaKit 仓库中开发 ideakit（统一使用 /home/laip/miniconda3/envs/vllm_d/bin/python，严禁安装或改动任何环境包）。请先执行 git status（如有未提交改动先本地 commit）并执行 git pull --no-rebase origin main 同步最新文档，随后完整阅读 docs/milestones/M3_TREE_AND_COMMUNITY.md，严格按照规范完成 Milestone 3（TreeQDEngine 与 CommunityEngine 深化及 8 个树/社区图方法预设，集齐全部 19 个注册方法）的全部开发、pytest 单测与 ruff 检查，完成后本地 git commit 并按文档末尾模板输出验收汇报。
```

### 3. 收官执行 Milestone 4 + 共享 GPU 挂载真实 `vLLM` 实测（M3 验收后复制给服务器 CLI Agent）
```text
你正在 /home/laip/zyx/ideagen/IdeaKit 仓库中开发 ideakit（统一使用 /home/laip/miniconda3/envs/vllm_d/bin/python，严禁安装或改动任何环境包）。请先执行 git status（如有未提交改动先本地 commit）并执行 git pull --no-rebase origin main 同步最新文档，随后完整阅读 docs/milestones/M4_EVAL_CLI_AND_VLLM_LIVE.md，严格按照规范完成：
1. Milestone 4 全开源顶会评测套件（CardNormalizer + InnoEval + TreePopper + 双盲对称 IdeationArena Elo + Vendi/Yield）与完整 CLI 命令开发，跑通全套离线 pytest 与 ruff 零告警；
2. 只读检查 nvidia-smi（0-3 号共享卡空闲显存）与 /home/laip/zyx/models/vllm_scripts（严禁修改原脚本、严禁影响卡上他人进程），以调低的 GPU_MEMORY_UTILIZATION 在 vllm_d 环境下安全拉起或连接本地 vLLM，生成 configs/server_live.yaml 并跑通真实的 ideakit check-endpoint、ideakit run 与 ideakit eval 端到端实测，收尾清理临时进程、本地 git commit 并按文档末尾模板输出完整收官汇报。
```
