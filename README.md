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
FAISS (for example, `faiss-cpu==1.10.0`). Python 3.10 matches the pinned
TABX source's dataclass defaults. Use separate, fixed lists of train and
validation record directories. Both arguments accept TABX env-centric NPY
records and `tabx-hdf5-2` collections. HDF5 requires `h5py`. The loader discovers
shards through descendant `manifest.json` files and verifies each shard's size and
SHA-256 before indexing. In distributed training, rank 0 checks the shared files
and other ranks reuse its verification when the local file state matches.
Pass a `data-merged` root to read
every registered shard underneath it, or pass separate task subdirectories to
select a disjoint train/validation split.

Both formats use executed actions, live ally slots and undiscounted team
rewards. For NPY, the executed actions come from `actions_behavior.npy`.
`--action-labels reference` uses `actions_reference.npy` as DT-only teacher
targets for NPY. HDF5 v2 uses `transitions/actions` and takes the timeout flag
from the episode end reason, so a natural finish at step 512 remains terminal.
The model estimates per-field max-absolute scales from live training
observations in either format.

Set `DATA_MERGED` to the path to your published HDF5 collection. Set `SPLIT`
to a new directory outside the collection. The split command holds out one
matched `half` and `high` shard pair per task by default, keeping those seeds
together. It writes manifests and symbolic links under `train` and `val`.
The four-GPU command then runs offline training and saves checkpoints.

```bash
python -m src.tabx_maicc.split_tabx_h5 "$DATA_MERGED" "$SPLIT"

torchrun --standalone --nproc-per-node=4 -m src.tabx_maicc \
  --seed 0 --em-updates "${EM_UPDATES}" --dt-updates "${DT_UPDATES}" \
  --train-records "$SPLIT/train" \
  --validation-records "$SPLIT/val"
```

After training exits successfully, read `final_checkpoint` from the training
run's `run.json` and use that path as `FINAL_CHECKPOINT`. For online evaluation,
install the TABX runtime dependencies in the same Python environment and
initialize the pinned checkout with `git submodule update --init --recursive -- TABX`. The default evaluation checkout is `MAICC/TABX/`, and the
application checks the checkout against the Git pointer and protocol revision.

Supply an evaluation protocol and select task IDs from
`1106_tasks_merged_multiagent.json`.

```json
{
  "tabx_revision": "f218a29009d53059cccb0c44ce358ef2ccc3d249",
  "physics": "default",
  "tasks": [
    {"task": "TASK_ID", "seeds": [101, 102, 103, 104]}
  ]
}
```

```bash
python -m src.tabx_maicc --evaluate-checkpoint "$FINAL_CHECKPOINT" \
  --train-records "$SPLIT/train" \
  --task-bank /path/to/1106_tasks_merged_multiagent.json \
  --eval-protocol /path/to/eval.json
```

Evaluation runs in one process. It loads the checkpoint's model and retrieval
config, observation scales and episode cap (512 by default). Use the same
training records for the offline retrieval bank. Evaluation checks the complete
ordered episode list, reward contract, dimensions, offsets and sources.
It uses the saved index directory name when the training split is available.
Pass `--index-root` if the bank has moved. A missing index or split triggers
a private rebuild in the evaluation output. Keep input files immutable because
these structural checks cannot detect every same-size substitution.

A full MAICC team plays the TABX Medium preset. Each completed episode can
enter online memory for the same task. The memory resets when the task changes,
and with `k=2` it can first contribute on episode three. Terminal wins and
timeouts come from TABX, which decides the win by team HP ratio at the pinned
revision. The Medium heuristic receives raw environment observations.

### Parallel evaluation and replay

Set `BASE` to the training output root, `FINAL_CHECKPOINT` to the DT file inside
its original run and `BANK` to the task JSON. Planning needs only Python, Git,
the checkpoint path, run metadata and split manifests.

```bash
common=(--base "$BASE" --checkpoint "$FINAL_CHECKPOINT" --task-bank "$BANK")
python eval_1206.py full "${common[@]}" --parallel-tasks 12 --plan-only
python eval_1206.py full "${common[@]}" --parallel-tasks 2 --task-ids 23 130 \
  --action-mode greedy --seed-mode train --selection-seed 1220 --dt-query-batch 16
```

The default standard protocol uses seeds 101–120 for 30 tasks. Use
`--seed-start 201` to move that range. The `train` diagnostic samples 20 seeds
per task before task filtering. It is available only for `full`. Both
`smoke` and `heldout` retain the original short and unseen protocols.
The default action policy is `decay`. One slot preserves the original model
batch shape. Compare traces before treating larger batches as equivalent.

The script prints the evaluation root. Repeat the same invocation with
`--resume-eval "$OUT"` to reuse verified tasks and restart incomplete tasks
at episode one. The launcher defaults to full traces. The lower-level module
defaults to summary. Use `--trace-tasks 130 --trace-episodes 1 2 20` to limit
detail without reducing the evaluated set, or `--trace-level summary` to
omit HDF5 output. Check the stage and retrieval CSVs alongside the original
metrics and combat reports. The attack selection rate divides attacks by the
total opportunities across covered episodes. An opportunity requires an active
non-healer with a target in range and an available attack before the action.
The rate is blank if any episode lacks these counts or there are no opportunities.

```bash
replay=(python -m src.tabx_maicc.eval_tools.replay --run "$OUT" --task 130 --episode 1)
"${replay[@]}" --events
"${replay[@]}" --step 1 --unit unit_02 --candidates
"${replay[@]}" --verify
"${replay[@]}" --compare-run "$OTHER_OUT"
```

Use `--file episode.h5` for standalone inspection. Steps start at one.
`--verify` reports which checks ran. Without JAX it skips key reconstruction.
Standalone traces may lack the source table, context database or legacy score weights.
New runs include `source_columns.json` to map compact agent indices back to the original columns.
The optional `--verify-env` requires JAX and the pinned TABX checkout.
The per-run `eval_inputs.json` maps offline source indices to episode keys,
and `contexts.h5` stores the actual agent histories. Online source indices
start at zero within the task. To unpack the DT valid mask use
`numpy.unpackbits(valid_bits)[:sum(widths)]`.

Use `--encoder-checkpoint` with `--dt-updates` for offline DT training from a
frozen encoder. Retrain CEM/DEM, rebuild the index and retrain DT after changing
the training observations or model semantics.

Use `--resume-em` to continue training CEM/DEM. Set `RUN` to the experiment root
and `EM_CHECKPOINT` to the original `em/checkpoints/00078000.pt` file. This
eight-GPU example completes the remaining 48,563 EM optimizer steps, opens or
builds the index for the final encoder, runs retrieval preflight and starts
DT from step zero. Omit `--dt-updates` to finish after EM.

```bash
torchrun --standalone --nproc-per-node=8 -m src.tabx_maicc \
  --config src/config/algs/MAICC_TABX_8GPU_ALIVE_V1.yaml \
  --resume-em "$EM_CHECKPOINT" --em-updates 126563 --dt-updates 126563 \
  --train-records "$RUN/data-split/train" --validation-records "$RUN/data-split/val" \
  --index-root "$RUN/indices" --results "$RUN/train-resume-em-78000"
```

Each resume creates a new run directory and records the source checkpoint,
stage and completed optimizer step in `run.json`. Both resume options restore
the model, Adam, AMP scaler, observation scales, seed, labels and counters.
Keep the original data splits, reward and training settings. The target for
the resumed stage must exceed its saved step. You can override
`microbatch_episodes`, `dt_microbatch_queries` and `validation_interval`.

New checkpoints also save the sampler and each worker's Torch RNG state.
For older checkpoints, rank 0 reconstructs sampling by replaying the draws
for all attempted updates, including skipped ones. If per-rank RNG states
are missing or the device type or world size changed, training logs a warning
and uses seeded generators. Dropout may then differ from the original run.

Resume a saved DT run on eight GPUs with four episodes per rank and a global
batch of 32. Set `DT_CHECKPOINT` to a saved file under `dt/checkpoints` and
`DT_UPDATES` to the total target optimizer step. Use the original data splits.

```bash
torchrun --standalone --nproc-per-node=8 -m src.tabx_maicc \
  --config src/config/algs/MAICC_TABX_8GPU.yaml \
  --resume-dt "$DT_CHECKPOINT" --dt-updates "$DT_UPDATES" \
  --train-records "$SPLIT/train" --validation-records "$SPLIT/val"
```

New DT runs first audit unfiltered retrieval on a fixed sample of training
episodes using frozen DEM weights with training dropout. If a same-episode,
same-slot target position is retrieved, subsequent training excludes the
query's original episode before selecting the Top-50 cosine candidates.
The training rerank then uses the original similarity threshold and
return rule. Set `exclude_query_episode: true` to exclude it proactively.
The audit and effective setting are saved to `retrieval_preflight.jsonl`.
A future width-128 control only changes `n_embd` in the config. A future
`k=1` DT run can reuse the same-width encoder and index.

### Outputs

Training records the config, data splits, seed and reward convention. DT
checkpoints and the training run record the DEM index version. The shared
offline index uses the frozen encoder, train split, observation scales and
episode cap as its version key.

- `curves.jsonl` and the phase's `updates.jsonl` record optimizer steps,
  training counters, losses, resource use, task sampling and DT slot steps.
  `index.jsonl` records valid offline candidate counts by time bucket and step.
- Training `validation.jsonl` records offline action NLL and accuracy by bucket.
  DT also evaluates the same labels with their retrieved context removed.
- Evaluation `run.json` records the checkpoint, DEM index version, task-bank
  hash, protocol hash, TABX revision and the paths of the imported environment
  and Medium preset. `episodes.jsonl` records a result per seed, including its
  task, opponent, win, return, length and timeout. `eval_summary.json` reports
  wins, episode counts and win rates overall and per task, along with retrieval
  and latency measurements.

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
