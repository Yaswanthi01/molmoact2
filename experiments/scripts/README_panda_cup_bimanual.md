# Dual-Panda cup dataset workflow

The source dataset uses separate per-arm fields and its recorded state/action EE
poses use different tool frames. Preparation therefore recomputes both EE poses
from joints with the same URDF and writes canonical vectors without modifying
the downloaded source.

## Analyze on any machine

```bash
python experiments/scripts/analyze_bimanual_lerobot_dataset.py
```

## Prepare on the Linux training machine

After installing the `experiments` environment:

```bash
python experiments/scripts/prepare_panda_cup_bimanual_dataset.py
export LEROBOT_DATA_ROOT="$PWD/datasets"
```

The derived dataset is written to
`datasets/kitalr/panda_cup_task_bimanual_ee_consistent_v3`. Its state is 30D
(joints, grippers, and current EE poses) and its action is 16D (absolute EE
poses and grippers). Both use `panda_link8` from
`panda_arm_updated_ee.urdf`. Videos are symlinked by default.

## Smoke training

Run the dataset-only preflight on any machine:

```bash
bash experiments/scripts/smoke_test_panda_cup_bimanual.sh --preflight-only
```

Run the full 20-step smoke training on an NVIDIA Linux machine:

```bash
bash experiments/scripts/smoke_test_panda_cup_bimanual.sh
```

The launcher runs the preflight first, disables external experiment logging,
and trains only the action expert. Override the duration or run name with
`SMOKE_STEPS` and `EXP_NAME`:

```bash
SMOKE_STEPS=50 EXP_NAME=my-ee-smoke \
  bash experiments/scripts/smoke_test_panda_cup_bimanual.sh
```

This command treats dual Panda as a new embodiment and initializes from the
generic MolmoAct2 checkpoint. The action is a 16D absolute bimanual EE target
with a 30-step horizon. Confirm the physical 31 cm grasp TCP and controller-side
frame before executing predictions on hardware.

## Paired Slurm smoke test

To queue a four-GPU preferred allocation and a one-GPU fallback allocation at
the same time, run from the repository root on the cluster:

```bash
bash experiments/slurm/submit_panda_cup_bimanual_ee_smoke_race.sh
```

The fallback may train while the preferred request is pending. When the
preferred allocation starts, it cancels the fallback and runs the smoke test.
If the fallback finishes successfully before that happens, the preferred job
exits without duplicating the completed test. Each allocation writes to a
separate checkpoint folder so cancellation cannot corrupt the preferred run.

Defaults follow the existing `ka` cluster recipes:

- preferred: four GPUs from `gpu_h100_short,gpu_h100_il`;
- fallback: one GPU from `gpu_h100_short`;
- 16 CPUs, 120 GB RAM, 30-minute limit;
- 20 training steps, action-expert-only, offline logging.

Resource choices can be overridden at submission time:

```bash
PREFERRED_GPUS=4 \
PREFERRED_PARTITION=gpu_h100_il \
FALLBACK_GPUS=1 \
FALLBACK_PARTITION=gpu_h100_short \
SMOKE_STEPS=50 \
MOLMO_VENV="$HOME/molmoact2-bimanual/.venv_molmoact312" \
  bash experiments/slurm/submit_panda_cup_bimanual_ee_smoke_race.sh
```
