# TABX DAgger 微调

从本分支仓库根目录运行。使用 MAICC 的 TABX 训练环境、固定版本的 TABX 子模块和已完成的 DT checkpoint。独立入口为 `python -m src.tabx_maicc.dagger`，默认配置见 [MAICC_TABX_DAGGER.yaml](src/config/algs/MAICC_TABX_DAGGER.yaml)。

默认每轮采集任务 23、130、208、4303 各 20 局。每轮用上轮结束时的 DT，首轮使用基础 DT。MAICC 贪心执行全部动作，High Coach 在局末标注。第一轮使用种子 20001–20020，后两轮依次顺延。三个采集组累计 240 局。每轮微调 2000 个有效更新步，原始离线监督与专家监督的损失权重分别为 0.7 和 0.3。

## 服务器准备

以下命令使用 Bash 数组，在同一个 shell 中执行。训练目录、任务库、索引和专家文件均为只读输入。每次新实验使用独立的空输出目录。

```bash
conda activate /mnt/cfs/shaopt/conda_envs/MAICC_TABX
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
git submodule update --init --recursive -- TABX
git submodule status

ROOT=/mnt/cfs/shaopt/data/MARL/yxq/MAICC/1220-30tasks
BASE_RUN="$ROOT/train-resume-em-78000/width-64_layers-8_heads-8/k-2/seed-0-5ce8af437f"
BASE_CKPT="$BASE_RUN/dt/checkpoints/00126563.pt"
TASK_BANK=/mnt/cfs/shaopt/data/MARL/task_file/1106_tasks_merged_multiagent.json
COACH_ROOT=/mnt/cfs/shaopt/data/MARL/yxq/epymarl/1128-coach-medium-32tasks-v1/runs
OUT="$ROOT/dagger/pilot-v1"

coach=(
  --config src/config/algs/MAICC_TABX_DAGGER.yaml
  --train-records "$ROOT/data-split/train"
  --task-bank "$TASK_BANK"
  --coach-run-root "$COACH_ROOT"
)
common=(
  "${coach[@]}"
  --base-dt "$BASE_CKPT"
  --validation-records "$ROOT/data-split/val"
  --index-root "$ROOT/indices"
  --device cuda
)
```

## 验证与短测

先复核 High 数据中的有效动作。每个任务以 `coach_overrides`、High 清单的 `tier_metrics.snapshot`、`coach_selection.json` 为查找顺序。补采任务可在配置中将任务编号字符串映射到包含 `agent.th`、`manifest.json`、`config.json` 的目录。显式路径仍需通过身份核对。缺少 High 模型或出现动作分歧时会停止。

```bash
python -m src.tabx_maicc.dagger verify-coach "${coach[@]}" \
  --tasks 23 130 208 4303 --episodes-per-task 10 --device cpu

CUDA_VISIBLE_DEVICES=0 python -m src.tabx_maicc.dagger preflight "${common[@]}"

CUDA_VISIBLE_DEVICES=0 python -m src.tabx_maicc.dagger run "${common[@]}" \
  --tasks 130 --rounds 1 --episodes-per-task 3 --updates-per-round 50 \
  --rollout-seed-start 40001 --results "$ROOT/dagger/smoke"
```

`preflight` 和正式运行会检查数据、模型、固定索引、种子隔离，并对每个任务重放首局 High 动作，核对初始观测及可用动作。默认每轮末使用整个原始验证集，短测若只检查训练通路，可复制 YAML 并设置 `validate_at_round_end: false`。索引缺失或版本不同会直接报错。

## 正式运行与恢复

单卡与四卡选一种。DDP 按任务轮流分配采集工作，任务内部按顺序运行，所有进程共享同一输出路径。微调对两类监督分别跨进程汇总每个槽位的有效样本数，各自按非空槽位取平均并乘以 10，最后按权重混合。训练交叉熵使用未屏蔽的 logits。

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.tabx_maicc.dagger run "${common[@]}" --results "$OUT"
```

```bash
torchrun --standalone --nproc_per_node=4 -m src.tabx_maicc.dagger run \
  "${common[@]}" --results "$OUT"
```

中断后使用相同设备类型、进程数和输出路径。以下为四卡示例。单卡时把 `torchrun --standalone --nproc_per_node=4` 换成 `python`。

```bash
torchrun --standalone --nproc_per_node=4 -m src.tabx_maicc.dagger resume \
  --resume-dagger "$OUT" --device cuda
```

- `dagger_state.json` 记录当前阶段、已发布的最近 checkpoint 和采集清单。采集中断后按顺序将已完成的实际轨迹插回在线记忆。未采完的单局从头开始，已写入 `.raw` 的完整局从标注继续。
- `rounds/round-*/collection/task-*/ep-*.h5` 中的 `transitions/actions_behavior` 是环境实际动作。`teacher/actions_reference` 只参与监督。`retrieval` 按 DT 输入顺序保存命中，在线 source 从当前采集组和任务的第 0 局索引开始。离线 source 对应原始训练划分中的下标。
- `rounds/round-*/diagnostics.json` 按任务、兵种、时段统计专家一致率和攻击指标。混淆矩阵行对应专家，列对应学生。每组还输出 `episodes.csv` 和 `summary.json`。这些结果对应本组采集开始时的模型。
- `dt/updates.jsonl` 和 `dt/validation.jsonl` 记录训练与验证指标。每 1000 步及轮末保存一次。中断恢复会从最近发布的 checkpoint 恢复模型、Adam、AMP 和各进程随机状态，重做尚未保存的更新。

## 对照实验

保持相同基础模型和总更新预算。下表参数附加到 `run`，每组指定不同的 `--results`。

| 组别 | 参数 |
|---|---|
| 原始模型 | 直接评估 `$BASE_CKPT` |
| 仅离线微调 | `--dagger-loss-weight 0 --rounds 1 --updates-per-round 6000` |
| 固定初始策略采集 | `--rounds 1 --collection-groups 3 --episodes-per-task 20 --updates-per-round 6000` |
| 三轮 DAgger | 使用默认值 |

`rounds/round-*` 按采集组编号。固定策略对照在首次更新前采完三组，每组重新初始化在线记忆。可选参数 `--diagnostic-run /path/to/separate-run` 会在基础模型及各轮结束时对另一份 DAgger 输出的第一组轨迹重新预测，写入 `fixed_diagnostics/`。该组需要使用相同训练数据和索引，采集种子须独立。预测保留原有行为历史和检索上下文，诊断数据不会加入训练。

## 独立评估

默认三轮末的 checkpoint 分别为 `00128563.pt`、`00130563.pt`、`00132563.pt`。保留同一输出目录的 `run.json`、训练和验证划分文件。切换工作目录到独立的 `codex/tabx-eval` 仓库，沿用前面的 shell 变量。

```bash
for STEP in 00126563 00128563 00130563 00132563; do
  CKPT="$OUT/dt/checkpoints/$STEP.pt"
  if [[ "$STEP" == 00126563 ]]; then CKPT="$BASE_CKPT"; fi
  python eval_1206.py full --base "$ROOT/dagger/evaluation/$STEP" \
    --checkpoint "$CKPT" --task-bank "$TASK_BANK" --task-ids 23 130 208 4303 \
    --parallel-tasks 4 --action-mode greedy --seed-mode standard --trace-level full
done
```

完整 30 任务评估时移除 `--task-ids 23 130 208 4303`。每任务 100 局独立测试时，分别传入 `--seed-start 30001`、`30021`、`30041`、`30061`、`30081`，每组 20 局，组间重置在线记忆。
