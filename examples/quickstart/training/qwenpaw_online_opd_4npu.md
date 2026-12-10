# QwenPaw 在线 OPD（4 卡最小示例）

用 verl 的在线 OPD（on-policy distillation）训练一个由外部 Agent 服务采样的学生：
QwenPaw 用自身 ReAct 循环在真实任务上采样，uni-agent 采集 token 级轨迹，教师对学生
**实际走完的最终序列**逐 token 打分，训练框架只回传蒸馏梯度。

本示例的目标是验证链路成立（采集 → 在线教师打分 → k3 蒸馏 → TransferQueue 回流），
不是产出「OPD 是否有效」的结论。

## 1. 链路

```text
dataset row
  → uni-agent framework 起 session，注入 Gateway 端点
  → Runner 通过 HTTP 驱动 QwenPaw
      → QwenPaw 的每次 LLM 调用经 Gateway 落到学生 vLLM
      → Gateway 记录 token、mask、logprob
  → 会话定稿
      → Runner 计算奖励并上报（可选）
      → framework 对最终 prompt_ids + response_ids 补一次教师前向，校验对齐
  → teacher_ids / teacher_logprobs 随轨迹写入 TransferQueue
  → trainer 做 k3 蒸馏（奖励不参与梯度）
```

与 uni-agent 已有的两种适配方式相比：

| | 白盒 `react` | 黑盒 `claude_code` | 本示例（QwenPaw） |
|---|---|---|---|
| 循环归属 | uni-agent framework | 外部 CLI harness | 外部常驻服务 |
| 执行位置 | 进程内 | Task sandbox | 独立 HTTP 服务 |
| 端点注入 | 每次构造 ChatModel | 环境变量 | 实例级 provider 配置 |
| 奖励来源 | Task 内 | Task 内 | Runner 内 |

## 2. 为什么需要教师钩子

verl 原生 OPD 的教师打分是 `AgentLoopManager` 后处理里的一步。uni-agent 用
`agent_loop_manager_class` 整体替换了 manager 与 worker，`_agent_loop_postprocess`
不存在，`teacher_client` 没有调用点，因此原实现会直接拒绝：

```python
if teacher_client is not None:
    raise ValueError("AgentFrameworkRolloutAdapter does not support teacher_client yet; ...")
```

本示例在 uni-agent 侧补上这一层：教师 manager 注入 framework worker，打分点前移到
会话定稿之后、写 TransferQueue 之前，保证教师看到的是学生实际生成的完整多轮序列，
而不是重放或重新 tokenize 的复现。verl 保持零改动。

## 3. 代码改动

| 文件 | 改动 |
|---|---|
| `uni_agent/framework/entry.py` | 不再拒绝 `teacher_client`；据此构造 `AsyncTeacherLLMServerManager` 并注入 worker |
| `uni_agent/framework/framework.py` | 新增 `_compute_teacher_outputs`：定稿后、入队前在线打分；`teacher_*` 按序列维嵌套（`ragged_idx=1`）；新增 `TeacherScoringError` 与对齐 fail-fast；契约类错误不再按 per-sample 降级 |
| `uni_agent/agents/qwenpaw/reward.py` | `ExactMatchReward`：抽取最后一行 `#### <answer>`，与评测同口径归一化 |
| `uni_agent/agents/qwenpaw/agent.py` | `task.metadata.answer_type == "em"` 时用 EM 奖励，否则沿用 GSM8K |
| `examples/quickstart/training/run_qwenpaw_opd_2wiki_4npu.sh` | 4 卡 OPD 启动脚本（2+2、k3、纯蒸馏） |
| `examples/quickstart/training/gen_2wiki_kb.py` | 2Wiki 数据切片生成器 |
| `examples/quickstart/training/run_qwenpaw_npu_megatron_vllm.sh` | 修正 3 处「注释塞进续行」导致命令被提前截断的问题 |

教师打分复用 verl 的 `AsyncTeacherLLMServerManager.compute_teacher_logprobs_single`，
token 语义、dummy 位与 next-token 对齐均与原生 OPD 一致。

### 3.1 三处不变式

- `teacher_ids` / `teacher_logprobs` 形状是 `[seq, k]`，ragged 维在序列维，必须显式
  声明 `ragged_idx=1`，否则末维会被当成 ragged 维。
- 对齐校验按 next-token 约定：`teacher_ids[j]` 对应 `sequence_ids[j+1]`，末位为 dummy。
  长度或逐位不一致直接抛 `TeacherScoringError`，不让错位数据流进 loss。
- 契约类错误（tokenizer 不一致、长度不符、端点配置错误）直通；环境类错误
  （超时、OOM、5xx）才保留 per-sample 降级，避免「训练不报错、只是凑不满 batch」。

## 4. 拓扑与配置

单机 4 卡（Ascend），学生池 2 卡 + 教师池 2 卡，QwenPaw 与 Gateway 不占卡：

| 角色 | 卡数 | 配置 |
|---|---|---|
| 学生池 | 2 | Megatron actor `TP=1 PP=1 DP=2`，param/grad/optimizer offload；vLLM rollout colocate |
| 教师池 | 2 | 独立 vLLM，`TP=1` × 2 replica，forward-only（`max_tokens=1` + `prompt_logprobs`） |
| QwenPaw | 0 | 已部署服务，CPU 侧，通过 HTTP 驱动 |
| Gateway | 0 | 2 个 gateway actor |

关键参数（脚本内可覆盖）：

| 项 | 值 |
|---|---|
| 学生 / 教师 | 同一权重（0.8B 级模型），同一 tokenizer |
| 数据 | 2Wiki 多跳 QA，`tool` 变体，取 16 题冒烟 |
| 长度 | prompt 4096 + response 12288 |
| batch | `train_batch_size=2`、`n=1`、mini batch 2、warmup 1 |
| 优化器 | lr `1e-6`、weight decay 0.1、entropy coeff 0 |
| 蒸馏 | `loss_mode=k3`、`use_task_rewards=False`、`use_policy_gradient=False` |
| Agent | `max_concurrent_sessions=1`、`trajectory_selection=longest`、`report_reward=True` |

## 5. 环境准备

```bash
export PY_BIN=python3                     # 3.12；与 vllm-ascend 同一解释器
export UA=/path/to/uni-agent
export VERL_ROOT=/path/to/verl
export PYTHONPATH=$VERL_ROOT:$UA:${PYTHONPATH:-}

source /usr/local/Ascend/ascend-toolkit/set_env.sh

$PY_BIN -m pip install --no-deps tensordict pyvers omegaconf codetiming
$PY_BIN -m pip install "TransferQueue==0.1.8" "qwenpaw==2.3.0"
$PY_BIN -m pip install -e "$UA" --no-deps

ray start --head
```

自检（路径不对时，后续故障会伪装成「模型乱答」）：

```bash
$PY_BIN - <<'PY'
import vllm, verl, uni_agent, transfer_queue
print(vllm.__file__, verl.__file__, uni_agent.__file__)
PY
which qwenpaw
npu-smi info
```

> 不要 `pip install vllm`：本示例面向 vllm-ascend 构建，上游 wheel 会覆盖 torch 并让
> NPU 不可见。

## 6. 数据准备

`gen_2wiki_kb.py` 需要 2WikiMultiHopQA 的 distractor split 数据。HF 镜像只提供
parquet，且 `context` / `supporting_facts` 是 JSON 字符串，需先还原成原始二元组结构：

```bash
$PY_BIN -m pip install -U huggingface_hub
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download xanhho/2WikiMultihopQA dev.parquet \
  --repo-type dataset --local-dir /tmp/2wiki

$PY_BIN - <<'PY'
import json
import pandas as pd

df = pd.read_parquet("/tmp/2wiki/dev.parquet")
rows = [{
    "_id": r["_id"],
    "type": r["type"],
    "question": r["question"],
    "context": [[t, c] for t, c in json.loads(r["context"])],
    "supporting_facts": [[t, s] for t, s in json.loads(r["supporting_facts"])],
    "answer": r["answer"],
} for _, r in df.iterrows()]
json.dump(rows, open("/tmp/2wiki/dev.json", "w"), ensure_ascii=False)
print(len(rows))
PY

cd "$UA/examples/quickstart/training"
$PY_BIN gen_2wiki_kb.py --data /tmp/2wiki/dev.json --out "$HOME/data/2wiki" \
  --sample 400 --heldout 100 \
  --types compositional,inference \
  --min-paragraphs 10 --seed 20261115
```

产物：`qa/tool/pool.parquet`（训练用）、`kb_episodes/<qid>/`（知识库切片）。
训练脚本会从 pool 里 `head` 出 16 题。

QwenPaw 侧准备：

- 启动 QwenPaw 服务，使用**自建 provider**（`freeze_url=false`），内置 provider 会忽略
  `base_url` 更新。
- 该 provider 的模型名必须与学生服务一致。
- 会话工作目录中为每个训练 qid 准备 `./kb_<qid>/`（可软链），内容来自 `kb_episodes/<qid>/`。
- 先用 `check_qwenpaw_connectivity.py` 验证 provider 可达。

## 7. 启动

```bash
MODEL_PATH=$HOME/models/student \
QWENPAW_API_URL=http://<qwenpaw-host>:8088 \
QWENPAW_PROVIDER_ID=<custom-provider-id> \
QWENPAW_WORKSPACE=/path/to/qwenpaw/conversation/workspace \
KB_ROOT=$HOME/data/2wiki \
./run_qwenpaw_opd_2wiki_4npu.sh
```

预期：日志出现 `teacher scored N trajectory(ies)`；第 1 步 `distill_loss ≈ 0`；
第 2 步起随 actor 漂移略升。

## 8. 验收判据与实测

| 编号 | 检查 | 实测结果 |
|---|---|---|
| E1 | 完成率 ≥ 90%，失败有明确 harness 报错 | 通过：17 个 session，0 空轨迹 |
| E2 | 每条轨迹都有 `teacher_ids/teacher_logprobs`，长度 = prompt + response | 通过 |
| E3 | tokenizer 对齐 fail-fast 通过 | 通过，未触发 |
| E4 | `distill_loss` 有限无 NaN；首步 k3 < 1e-3；pg 项为 0 | `5.57e-4`，`actor/loss == distill/loss` |
| E5 | actor 更新后 distill_loss 回升 | `0.00056 → 0.00114 → 0.00154 → 0.01158` |

E1–E5 通过说明链路成立：轨迹采得到、教师字段齐全且对齐、梯度来自教师项。E5 的上升
只反映极小 lr/batch 下的正常漂移。

## 9. 已知限制

- **教师与学生同权重**：step 0 的 k3 数学上接近 0，本示例不提供有效性结论；正式实验
  需要换更强的教师（SFT 或更大模型）。
- **QwenPaw 串行**：provider `base_url` 是实例级配置，并发会话会互相覆盖，因此
  `max_concurrent_sessions` 固定为 1。更合适的做法是每个会话创建只指向该会话端点的
  临时 provider，再通过请求里的 `model_slot_override` 选中。
- **教师池隔离**：目标拓扑是 2+2 物理隔离；若集群按 placement group 重新分配设备，
  两池可能共享 4 卡，显存与墙钟数据会失真。
- **流超时重放**：QwenPaw 对流式响应超时后会重试且不回滚本轮已写入的消息，可能产出
  重复 assistant 段。这类轨迹不报错、只静默变长，训练前应扫描 `response_ids` 的长片段
  重复并整条 `mask=0` 或丢弃；根因修复需要在 QwenPaw 重试前回滚。
