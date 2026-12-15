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

## Full 50k training

```bash
bash experiments/slurm/submit_panda_cup_bimanual_ee_full_train.sh
```

Optional settings can be supplied as environment variables:

```bash
FULL_RUN_NAME=my-experiment \
TRAIN_STEPS=50000 \
SAVE_INTERVAL=5000 \
GLOBAL_BATCH_SIZE=32 \
PREFERRED_GPUS=2 \
FALLBACK_GPUS=1 \
bash experiments/slurm/submit_panda_cup_bimanual_ee_full_train.sh
```

Each logical run is stored below `$HOME/molmoact2-runs/<run-name>/`:

```text
<run-name>/
├── checkpoints/                 # shared across all resumed segments
├── jobs/<job-id>/
│   ├── stdout.log
│   ├── stderr.log
│   ├── environment.txt
│   ├── slurm_job.txt
│   └── training_layout.txt
├── status/                      # completion and next-job markers
├── coordination/                # initial allocation-race state
├── run.env                      # immutable run settings
├── submitted_jobs.tsv           # initial preferred/fallback IDs
├── jobs.tsv                     # completed segment history
├── cluster_snapshot_at_submit.txt
└── git_status_at_submit.txt
```

The initial preferred/fallback jobs compete to claim the run. Only the winner
trains. If one allocation cannot reach the target before its wall-time-safe
training limit, it saves a checkpoint and submits another job with an `afterok`
dependency. The continuation uses the same run directory and resumes from the
latest checkpoint.
