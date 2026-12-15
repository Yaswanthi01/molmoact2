# Panda bimanual dataset contract for the current MolmoAct2 training flow

This note describes the interface actually consumed by the current `experiments/` training path. It distinguishes data that must exist in the LeRobot dataset from values supplied by the registered mixture or training configuration.

## Bottom line

The registered `panda_cup_bimanual` mixture expects the LeRobot repo `kitalr/panda_cup_task_bimanual_ee_consistent_v3`, with:

- a 30-D `float32` `observation.state` vector;
- a 16-D `float32` `action` vector;
- RGB observations at `observation.images.main.left`, `observation.images.left.gripper.rgb`, and `observation.images.right.gripper.rgb`, in that configured order;
- usable LeRobot metadata and statistics for `observation.state` and `action`;
- the ordinary LeRobot episode/frame structure needed for temporal sampling.

The canonical state ordering is, per arm, joints 0–6, gripper, EE xyz, and EE quaternion wxyz. The canonical action ordering is, per arm, EE xyz, EE quaternion wxyz, and gripper. Both EE poses are recomputed from their respective joint vectors with `panda_arm_updated_ee.urdf` and `panda_link8`; the mismatched raw EE fields are not copied into these vectors.

The real and registered action dimension is **16-D**. Checkpoint loading adjusts the action expert from the released capacity when necessary.

## Required dataset fields and metadata

### 1. State and action vectors

For this registered mixture, each data row must expose:

| Key | Required shape/type | Meaning |
| --- | --- | --- |
| `observation.state` | `[30]`, `float32` | per arm: 7 joints, gripper, EE xyz, EE quaternion wxyz |
| `action` | `[16]`, `float32` | per arm: absolute EE xyz, EE quaternion wxyz, gripper |

The wrapper requires non-empty configured `state_keys` and `action_keys`, extracts every configured key, and raises if a configured vector key is absent. Preparation enforces 30D state and 16D action and writes matching feature declarations and statistics.

The mixture describes the control convention as `absolute bimanual end-effector pose with current EE poses in state`; the numeric action follows that convention.

### 2. Three image observations

The current registration requires all three of these keys:

1. `observation.images.main.left`
2. `observation.images.left.gripper.rgb`
3. `observation.images.right.gripper.rgb`

They are selected in this exact order by the mixture (`data_mixtures.py:400-404`). With fixed camera ordering, tag metadata must contain a non-empty `camera_keys` list (`lerobot_wrapper.py:940-953`); at sample time every selected key must be present or loading fails (`:2422-2442`). Images may be backed by standard LeRobot video features: the wrapper asks `LeRobotDataset` for temporal rows and converts the returned tensors/arrays into uint8 image frames (`:1088-1121`, `:1159-1181`). No special Panda image resolution is hard-coded; optional resizing is configuration through `LEROBOT_IMAGE_RESIZE` (`:2658-2662`).

### 3. Language/task value

A language instruction is functionally expected for useful conditioned training, but the wrapper does not hard-fail when it is absent. It searches `task` (the default question key), then `language_instruction`, then `task`, normalizes the first non-empty value, and otherwise returns an empty string with a warning (`lerobot_wrapper.py:2378-2420`, `:2663-2666`, `:2870-2876`).

Therefore:

- preferred/normal LeRobot contract: provide `task`/task metadata so `LeRobotDataset` yields a task string per row;
- fallback accepted by code: `language_instruction`;
- technically loadable but not suitable: no language, producing an empty prompt question.

Extra annotated-language sidecars are optional. `tasks_annotated.parquet` and `task_to_episode.parquet` are consulted only when annotated-task modes are enabled; failures fall back to original LeRobot tasks (`lerobot_wrapper.py:1414-1432`, `:2188-2225`, `:2227-2311`).

### 4. Standard temporal/episode structure

The configured Panda horizon is 30. The wrapper constructs observation indices and 30 action indices and converts them to per-feature delta timestamps using dataset FPS (`lerobot_wrapper.py:1184-1221`). It then requires the returned action tensor to have exactly the tag horizon before any global-horizon padding (`:1279-1307`). Thus the dataset must be a valid episode-aware LeRobot dataset with sufficient `fps`, episode boundaries, timestamps/video timing, and action rows for `LeRobotDataset` to provide the requested 30-step chunk (with LeRobot's normal boundary padding/masks).

`episode_index`, `frame_index`, `timestamp`, `index`, and `task_index` are standard LeRobot bookkeeping rather than Panda-only model inputs. The wrapper uses them for task progress, episode-aware camera randomization, optional annotated-task sampling, and output metadata (`lerobot_wrapper.py:1800-1841`, `:2127-2135`, `:2651-2657`, `:2768-2787`). Preserve them in a converted dataset.

### 5. Feature declarations and normalization statistics

`meta/info.json` must declare the selected vector/image features in ordinary LeRobot v3 format, and `meta/stats.json` must contain statistics for every configured state key. The stats collector loads `LeRobotDatasetMetadata.features` and `.stats` (`stats.py:455-466`), requires `action_key` and all `state_keys` in tag metadata (`:478-488`), and hard-fails if any configured state key lacks stats (`:529-533`). Action stats are also needed for normal continuous action training: the collector includes them when present (`:543-551`), and the wrapper cross-checks the observed action dimension against the action-stat dimension (`lerobot_wrapper.py:2600-2608`).

For multiple repos grouped under one tag, every selected action/state feature must have names and those names must match exactly after known canonicalization (`stats.py:489-525`). That multi-repo rule does not currently affect the one-repo Panda tag, but providing the canonical names remains strongly preferable. The supplied preparation script does so (`prepare_panda_cup_bimanual_dataset.py:45-53`, `:83-92`).

## Required tag/mixture configuration (not dataset columns)

The wrapper requires a repo-to-tag mapping plus per-tag metadata. Required fields are `action_key`, `state_keys`, `normalize_gripper`, `action_horizon`, `n_action_steps`, `setup_type`, and `control_mode`; fixed camera mode also requires `camera_keys` (`lerobot_wrapper.py:901-999`). The helper additionally records `action_dim`, defaulting to 32 (`data_mixtures.py:35-94`, `:104-151`).

For `panda_cup_bimanual`, the current choices are:

| Setting | Current value | Status |
| --- | --- | --- |
| repo ID | `kitalr/panda_cup_task_bimanual_ee_consistent_v3` | registration choice |
| tag | `panda_cup_bimanual` | normalization/config namespace |
| action key | `action` | binds required dataset field |
| state keys | `['observation.state']` | binds required dataset field |
| camera keys | main-left, left wrist, right wrist | binds required fields and order |
| `normalize_gripper` | `false` | normalization choice; gripper dimensions are masked from default normalization when names contain `gripper` (`stats.py:250-275`, `:370-414`) |
| `action_horizon` | 30 | temporal sampling/training choice |
| `n_action_steps` | 30 | rollout/inference consumption choice; must not exceed horizon |
| `action_dim` | 16 | real and configured action dimension |
| setup text | bimanual Franka Panda tabletop cup description | prompt choice |
| control text | absolute bimanual end-effector pose with current EE poses in state | prompt/semantic choice |

The training planner requires positive per-tag `action_horizon`, `n_action_steps`, and `action_dim`, enforces `n_action_steps <= action_horizon`, and derives global maxima across tags (`train_plan.py:62-135`). Changing these values does not require renaming dataset columns, but the action horizon must remain compatible with temporal sampling and the checkpoint/model configuration.

## Training-mode choices, not base dataset requirements

- `action_format` may be `continuous`, `discrete`, or `both`; discrete modes additionally require an action tokenizer, and the tokenizer path supports at most 32 action dimensions (`train_plan.py:184-204`; `lerobot_wrapper.py:2911-2943`).
- `state_format` may be `continuous`, `discrete`, or `both` (`lerobot_wrapper.py:30-33`, `:2915-2922`).
- Continuous output adds padded `action`, `action_horizon_is_pad`, and `action_dim_is_pad` to the Molmo example; these are generated by the wrapper, not stored as source columns (`lerobot_wrapper.py:2829-2841`).
- The model-side LeRobot processor expects at least one image, `observation.state`, action shaped `[B,T,D]`, and a real action dimension no greater than the model maximum (`lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py:573-617`). It derives task text from complementary `task`, observation `task`, `observation.language`, or `language_instruction` (`:673-696`).
- Depth fields (`depth_buffer_codes`, optional `depth_updated_mask`, companion depth datasets) are required only when a depth-output style is enabled; ordinary Panda action fine-tuning does not require them (`lerobot_wrapper.py:2694-2755`).
- Image augmentation, resize, camera randomization, packing, batch size, LoRA/full/action-expert-only tuning, and optimizer settings are training choices, not dataset schema.

## Checkpoint choice for this setup

This project treats dual Panda as a new embodiment and initializes from
`allenai/MolmoAct2`. BimanualYAM is not used by the Panda recipe and is not part
of the dataset contract.

The general project guidance names `allenai/MolmoAct2` as the standard fine-tuning foundation and recommends embodiment-specific fine-tuned checkpoints only when the target embodiment is similar; generic use should use the base checkpoint (`README.md:61-68`, `:72-80`, `:94-96`). The LeRobot documentation likewise permits initialization from any released MolmoAct2 HF checkpoint through `policy.checkpoint_path`, or from a LeRobot-saved checkpoint through `policy.path` (`lerobot/docs/source/molmoact2.mdx:53-66`, `:111-117`).

The local Panda smoke recipe therefore uses the generic foundation checkpoint.
A future compatible Panda checkpoint could also be used, provided its action
mode, model capacity, and training configuration are compatible.

## Minimal acceptance checklist

- [ ] LeRobot v3 dataset opens through `LeRobotDatasetMetadata` and `LeRobotDataset`.
- [ ] `meta/info.json` declares the three configured image keys, 30-D `observation.state`, and 16-D `action`.
- [ ] Every row yields those three images and both vectors.
- [ ] State ordering is left joints/gripper/EE pose followed by right joints/gripper/EE pose.
- [ ] Action ordering is left EE pose/gripper followed by right EE pose/gripper.
- [ ] Both EE pose streams were recomputed from joints with the same URDF and frame.
- [ ] `meta/stats.json` contains dimensionally correct state and action statistics and names.
- [ ] Standard episode/frame/timestamp/index fields and task metadata are preserved.
- [ ] Thirty-step action sampling works within LeRobot's episode-aware delta-timestamp path.
- [ ] A non-empty task instruction is available under normal LeRobot `task` handling (or `language_instruction`).
- [ ] Training uses the `panda_cup_bimanual` registration, or an intentionally equivalent tag configuration.
- [ ] Training initializes from `allenai/MolmoAct2` or an intentionally selected Panda checkpoint.
