# Panda EE-State Training Variants

This flow creates two non-overwriting MolmoAct2 Panda drawer experiments.

## Variants

### 1. EE State + Absolute Action

Dataset:

```text
datasets/panda_drawer_ee_state_absolute_molmoact2_v3
```

Training mixture:

```text
panda_drawer_ee_state_absolute
```

Model input:

```text
images
+ joint_pos(7)
+ gripper(1)
+ current_ee_pos(3)
+ current_ee_quat_wxyz(4)
```

Model output:

```text
absolute_ee_pos(3)
+ absolute_ee_quat_wxyz(4)
+ gripper(1)
```

This is the lowest-risk experiment. It keeps the same output contract as the
current model, so the existing MolmoAct2 server and imikit inference path should
still understand the action format.

### 2. EE State + Relative Action

Dataset:

```text
datasets/panda_drawer_ee_state_relative_molmoact2_v3
```

Training mixture:

```text
panda_drawer_ee_state_relative
```

Model input:

```text
images
+ joint_pos(7)
+ gripper(1)
+ current_ee_pos(3)
+ current_ee_quat_wxyz(4)
```

Model output:

```text
delta_ee_pos(3)
+ delta_ee_quat_wxyz(4)
+ gripper(1)
```

The relative action is computed per row:

```text
delta_ee_pos = action.ee_pos - observation.proprio.ee_pos
delta_ee_quat = inverse(observation.proprio.ee_rot) * action.ee_rot
```

Quaternion signs are aligned before computing the relative quaternion, and the
relative quaternion is normalized.

This experiment requires imikit to convert relative actions before robot execution:

```text
target_ee_pos = current_ee_pos + predicted_delta_ee_pos
target_ee_quat = current_ee_quat * predicted_delta_ee_quat
```

The matching imikit eval template is:

```text
config/molmoact2/eval_real_ee_state_relative.yaml
```

## Prepare Datasets

Run from the repo root on the training machine:

```bash
cd ~/molmoact2

python experiments/scripts/prepare_panda_drawer_ee_state_dataset.py \
  --variant absolute \
  --symlink-videos

python experiments/scripts/prepare_panda_drawer_ee_state_dataset.py \
  --variant relative \
  --symlink-videos
```

Use `--overwrite` if you intentionally want to recreate one of the prepared
datasets.

## Train

Action-head-only, 50k, global batch size 16:

```bash
sbatch experiments/slurm/panda_ee_state_absolute_action_50k_bs16.slurm
sbatch experiments/slurm/panda_ee_state_relative_action_50k_bs16.slurm
```

Both scripts:

- start fresh from `allenai/MolmoAct2`
- train only the action expert/action head
- keep VLM frozen
- use `action_horizon=30`
- use `n_action_steps=30` in the tag metadata
- preserve milestones at `step10000`, `step20000`, `step30000`, `step40000`, and `step50000`

## Checkpoints

Absolute:

```text
checkpoints/panda-ee-state-absolute-action-h30s30-bs16-50k
checkpoints/panda-ee-state-absolute-action-h30s30-bs16-50k-milestones
```

Relative:

```text
checkpoints/panda-ee-state-relative-action-h30s30-bs16-50k
checkpoints/panda-ee-state-relative-action-h30s30-bs16-50k-milestones
```

## Suggested Test Order

1. Train and evaluate `panda_drawer_ee_state_absolute`.
2. If absolute output still snaps, train/evaluate `panda_drawer_ee_state_relative`.

The matching imikit eval templates are:

```text
config/molmoact2/eval_real_ee_state_absolute.yaml
config/molmoact2/eval_real_ee_state_relative.yaml
```
