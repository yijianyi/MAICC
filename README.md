# MAICC: Multi-agent In-context Coordination via Decentralized Memory Retrieval

This is the implementation of the AAAI 2026 paper "Multi-agent In-context Coordination via Decentralized Memory Retrieval". The appendix of the paper is available at this [MAICC_supp.pdf](https://www.lamda.nju.edu.cn/jiangt/MAICC_supp.pdf).

### Install Python environment

Install Python environment with conda:

```bash
conda create -n MAICC python=3.8 -y
conda activate MAICC 
pip install pip==24.0
pip install setuptools==63.2.0
pip install wheel==0.38.4
pip install -r requirements.txt
pip install -e lb-foraging/
pip install -e smacv2/
```

### Install StarCraft

```bash
bash install_sc2.sh
```

### Run experiments

We provide the data link to the full dataset by this [Google Drive URL](https://drive.google.com/file/d/1V1YoCFE2bfnmA_whSyYgbuyXz_8zW5BY/view?usp=drive_link). Unzip datasets.zip into the MAICC/datasets folder.

You can run the following scripts to perform experiments in the paper.
```bash
bash lbf_small_train.sh
bash lbf_train.sh
bash sc2v2_train.sh
```

## TABX MAICC

The TABX entry point uses the original MAICC CEM/DEM and DT objectives with
TABX env-centric records and the pinned TABX submodule for rollouts. The first-round
[configuration](src/config/algs/MAICC_TABX.yaml) uses width 64, eight layers,
eight heads, two retrieved episodes, a 512-step cap, and 32 episodes per
optimizer update across all ranks. The observation MLP stays at width 64.
The default one-episode microbatch controls memory through gradient accumulation.
Each update draws one task uniformly and samples all 32 episodes from it.
Tasks with fewer than 32 complete episodes are sampled with replacement.
DT draws one decision step per original ally slot for the entire update.
Only live, valid labels count, and the loss sums the per-slot global averages.

### Inputs and launch

Use Python 3.10, PyTorch 2.7, Transformers 4.46.3, NumPy, PyYAML, and
FAISS (for example, `faiss-cpu==1.10.0`). Install the TABX runtime
dependencies in the same Python environment and initialize the pinned
checkout for DT training and online evaluation. Python 3.10 matches
`TABX/.python-version` and supports the pinned source's dataclass defaults.

```bash
git submodule update --init --recursive -- TABX
```

Keep
separate, fixed lists of train and validation record directories. The loader
uses `reset`, `episode_id`, `done`, and `truncation` to recover original
episodes and drops a trailing fragment shorter than the cap. Only live team-0
slots contribute action supervision or retrieval keys. Team return is the
undiscounted sum of `reward_team[:, 0]` once per transition. CEM, DEM, retrieval and DT histories
always use
`actions_behavior.npy`. Pass `--action-labels reference` for a DT-only teacher
target comparison with `actions_reference.npy`. The default DT targets are
the executed actions. The model uses per-field max-absolute scales estimated
from live observations in the training split. The same scales are used
online and leave invisible and empty zero entries at zero. TABX heuristics
receive the raw environment observations.

Supply a JSON validation protocol with these fields. The values below illustrate
the schema. Use task IDs from `1106_tasks_merged_multiagent.json` and
lengths measured by the reference policy at the recorded TABX revision. The
task bank declares 10 ally slots, 10 enemy slots and 10 zone slots, producing
378 observation features and 8 actions per unit.

```json
{
  "tabx_revision": "f218a29009d53059cccb0c44ce358ef2ccc3d249",
  "episode_limit": 512,
  "physics": "default",
  "reference_policy": "advanced",
  "enemy_policy": "advanced",
  "long_episode_min": 384,
  "reference_lengths": {"task_id_from_bank": 421},
  "lineups": [
    {"task": "task_id_from_bank", "lineup": "full", "replacement_slots": [], "policy_tier": null, "online_memory": false, "seeds": [101, 102, 103, 104]},
    {"task": "task_id_from_bank", "lineup": "mixed", "replacement_slots": [0, 1], "policy_tier": "novice", "focal_policy": "maicc", "teammate_lineup_seen": false, "online_memory": false, "seeds": [101, 102, 103, 104]},
    {"task": "task_id_from_bank", "lineup": "mixed", "replacement_slots": [0, 1], "policy_tier": "novice", "focal_policy": "maicc", "teammate_lineup_seen": false, "online_memory": true, "seeds": [101, 102, 103, 104]},
    {"task": "task_id_from_bank", "lineup": "mixed", "replacement_slots": [0, 1], "policy_tier": "novice", "focal_policy": "expert", "teammate_lineup_seen": false, "online_memory": false, "seeds": [101, 102, 103, 104]}
  ]
}
```

Set `reference_lengths` from historical reference-policy rollouts using the
same TABX revision, physics, and 512-step cap. At `f218a29`, TABX awards
the terminal win by team HP ratio, including pure timeouts. Remeasure
AnyTABX reference lengths and win rates under the pinned environment before
using them for comparison. Use each task's historical median and fix the
group threshold before the first MAICC run.
A lineup's ordered seeds define its adaptation sequence. Online memory is
cleared at each lineup boundary and follows the original `k`-episode warm-up
and offline/online mixture. MAICC uses the original soft-policy decay by
episode number. Paired lineups share task, replacement policy and slots,
opponent, ordered seeds, and action sampling schedule. Expert controls the
remaining ally slots using the TABX Expert preset. Use `teammate_lineup_seen`
to record known training exposure, or omit it when lineup provenance is
unknown. Task exposure is derived from the training split.

```bash
torchrun --standalone --nproc-per-node=4 -m src.tabx_maicc \
  --seed 0 --em-updates "${EM_UPDATES}" --dt-updates "${DT_UPDATES}" \
  --train-records /path/to/train-records \
  --validation-records /path/to/fixed-validation-records \
  --task-bank /path/to/1106_tasks_merged_multiagent.json \
  --validation-protocol /path/to/validation.json
```

DT and online evaluation verify that the TABX checkout matches the
MAICC gitlink and the protocol's `tabx_revision`. By default they load
`MAICC/TABX/`. An explicit `--tabx-repo` must point to a checkout of the
same revision. CEM/DEM-only training can run before initializing TABX.

Use `python -m src.tabx_maicc` for one device. The update counts are explicit
per phase. Use `--encoder-checkpoint` with `--dt-updates` to start DT from a
frozen encoder, or `--evaluate-checkpoint` to replay the DT checkpoint's fixed
validation protocol. Retrain CEM/DEM, rebuild the index and retrain DT after
the normalization and completion changes. Existing weights can be run with
`--evaluate-checkpoint ... --legacy-smoke` for an interface smoke test.

DT runs first audit unfiltered retrieval on a fixed sample of training
episodes using frozen DEM weights with training dropout. If a same-episode,
same-slot target position is retrieved, subsequent training excludes the
query's original episode before selecting the Top-50 cosine candidates.
The training rerank then uses the original similarity threshold and
return rule. Set `exclude_query_episode: true` to exclude it proactively.
The audit and effective setting are saved to `retrieval_preflight.jsonl`.
A future width-128 control only changes `n_embd` in the config. A future
`k=1` DT run can reuse the same-width encoder and index.

### Outputs

Each run records the config, data splits and versions, seed, validation protocol,
and reward convention. DT and online evaluation record the TABX checkout,
revision, imported environment and heuristic modules, and preset paths in
`run.json`. Checkpoints and run directories include model width,
depth, head count, and `k`. The shared offline index uses the frozen encoder,
train split, observation scales, and episode cap as its version key. DT checkpoints record that
version, so a change to `k` can reuse the index and a change to width gets an
independent one.

- `curves.jsonl` uses the existing Logger and aligns each phase on
  `optimizer_step`. The phase's `updates.jsonl` also includes cumulative
  episodes, valid transitions, abnormal updates, loss numerators and counts,
  per-rank CUDA peaks, task sampling and duplicate rates, shared DT slot steps,
  and sampled module profiles. Token counts use episode
  length for CEM/DEM and query prefix length for DT.
- `index.jsonl` records valid offline candidate counts by time bucket and
  timestep. Train and validation retrieval metrics report Top-k scores and
  returns, distinct original episodes, online hits, shortages, same-episode
  and same-slot hits, and empty context slots. Empty slots have no valid tokens.
- `validation.jsonl` records per-bucket action NLL and accuracy. DT also
  measures the same targets with their retrieved context removed. Live
  validation logs full-team, fixed long-group, and mixed first-episode win
  rates, mixed-team recovery, and median and P95 latency by module. FAISS
  timing includes all ally queries in each environment step, with individual
  query latency logged separately. Median/P95 latency is also grouped by
  environment timestep, including 385–512. Each completed rollout is
  written to `episodes.jsonl` with checkpoint, task, seed, lineup, policy,
  training exposure, sampling probability, online hit ratio, action trace
  hash, outcome, return, and duration.

### A800 acceptance

Use the default configuration for the longest-input checks. Choose an
active ally count and observation dimensions matching the formal dataset.

```bash
python -m src.tabx_maicc.benchmark em --device cuda --agents 10 --obs-dim 378 --actions 8
python -m src.tabx_maicc.benchmark dt --device cuda --agents 10 --obs-dim 378 --actions 8
```

Each command measures the forward pass, backward pass and first Adam update.
DT uses two full 512-step context examples and a full 512-step query. If
concurrent DT units exceed memory, rerun with `--dt-queries-per-backward 1`
and set `dt_microbatch_queries: 1` in the training config. This keeps each
query's full history and accumulates its gradients in the same optimizer update.
