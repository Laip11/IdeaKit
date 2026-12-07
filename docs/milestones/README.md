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

## 三、 服务器端每阶段极简操作流（每次仅需 2 行 Prompt）

### 首次同步本文档库（在服务器终端执行一次）
```bash
cd /home/laip/zyx/ideagen/IdeaKit
git add -A && git commit -m "feat(m1): complete backends, temporal firewall, and knowledge builders"
git pull --no-rebase
```
*（注：`docs/milestones/` 下均为新增文件，与服务器 Milestone 1 修改文件零重叠，`git pull --no-rebase` 不会产生任何冲突。）*

### 驱动服务器 Agent 依次推进 M2 → M3 → M4

1. **执行 Milestone 2 时发给服务器 Agent**：
   > 请先阅读仓库中的 `docs/milestones/M2_PIPELINE_AND_LOOP.md`，严格按照文档中的所有架构细节、方法源码对标要求与环境红线，完成 Milestone 2 的全部代码开发与离线单测验收，并按文档末尾模板输出汇报。

2. **执行 Milestone 3 时发给服务器 Agent**：
   > 请先阅读仓库中的 `docs/milestones/M3_TREE_AND_COMMUNITY.md`，严格按照文档规范完成 Milestone 3 的树搜索/QD 与学术社区图引擎及 8 个方法预设开发与单测验收，并按文档末尾模板输出汇报。

3. **执行 Milestone 4（含挂载 `/home/laip/zyx/models/vllm_scripts` 实测）时发给服务器 Agent**：
   > 请先阅读仓库中的 `docs/milestones/M4_EVAL_CLI_AND_VLLM_LIVE.md`，严格按照文档完成 Milestone 4 开源评测套件与 CLI 开发、离线单测，并检查 `0-3` 号卡显存与 `/home/laip/zyx/models/vllm_scripts`，以低 `GPU_MEMORY_UTILIZATION` 安全拉起或连接本地 `vLLM` 完成真实端到端生成与评测验收。
