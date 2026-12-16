# Panda bimanual Slurm runs

## Inspect GPU availability

```bash
bash experiments/slurm/show_gpu_availability.sh
```

bwUniCluster restricts direct `sinfo` node queries to administrators. This
wrapper uses the supported `sinfo_t_idle` command and also displays the user's
queue and Slurm's estimated start times.

## Smoke test

```bash
bash experiments/slurm/submit_panda_cup_bimanual_ee_smoke_race.sh
```

The smoke test races a preferred multi-GPU long-queue allocation against a
one-GPU short-queue allocation.

## Full training (`TRAIN_STEPS=30000`, `SCHEDULER_T_MAX=80000` by default)

```bash
bash experiments/slurm/submit_panda_cup_bimanual_ee_full_train.sh
```

Optional settings can be supplied as environment variables:

```bash
FULL_RUN_NAME=my-experiment \
TRAIN_STEPS=30000 \
SCHEDULER_T_MAX=80000 \
SAVE_INTERVAL=6000 \
GLOBAL_BATCH_SIZE=64 \
DEVICE_BATCH_SIZE=2 \
PREFERRED_GPUS=2 \
FALLBACK_GPUS=1 \
PREFERRED_PARTITIONS=gpu_h100,gpu_h100_il,gpu_a100_il \
FALLBACK_PARTITIONS=gpu_h100,gpu_h100_il,gpu_a100_il \
ENABLE_SHORT_PREEMPT=1 \
SHORT_PARTITIONS=gpu_h100_short,gpu_a100_short \
bash experiments/slurm/submit_panda_cup_bimanual_ee_full_train.sh
```

To continue an already-completed run directory to a higher target later (keeping
its checkpoints and `SCHEDULER_T_MAX`):

```bash
RESUME_EXISTING=1 \
FULL_RUN_NAME=my-experiment \
TRAIN_STEPS=50000 \
bash experiments/slurm/submit_panda_cup_bimanual_ee_full_train.sh
```

Each logical run is stored below `$MOLMO_RUN_ROOT/<run-name>/` (default `$HOME/molmoact2-runs/<run-name>/`):

```text
<run-name>/
├── checkpoints/                 # shared across all resumed segments
├── jobs/<job-id>/
│   ├── stdout.log
│   ├── stderr.log
│   ├── environment.txt
│   ├── slurm_job.txt
│   └── training_layout.txt
├── status/                      # completion and active/next race job IDs
├── coordination/                # initial and per-segment race/handoff state
├── run.env                      # immutable run settings
├── submitted_jobs.tsv           # initial preferred/fallback/short IDs
├── segment_races.tsv            # race history across all segments
├── jobs.tsv                     # completed segment history
├── cluster_snapshot_at_submit.txt
└── git_status_at_submit.txt
```

Each segment launches a **2-tier long race + preemptible short runner**:
- **Long (`preferred` 2 GPUs, `fallback` 1 GPU)** race across `gpu_h100,gpu_h100_il,gpu_a100_il` (`47:30:00`).
- **Short (`short` 1 GPU)** runs on `gpu_h100_short,gpu_a100_short` (`00:30:00`, `20 min` training limit) **without cancelling the pending long jobs**, chaining 20-min short segments while long jobs wait in queue.
- If a **long** job gets a node while a short job is running, it writes `preempt_short`, waits for the short job to save its latest checkpoint and exit cleanly, and immediately resumes from that exact step on the long allocation. If the long job hits its 45h segment limit before `TRAIN_STEPS`, it saves a checkpoint and launches a fresh race for the next segment.
