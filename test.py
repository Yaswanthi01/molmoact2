# from pathlib import Path
# from lerobot.datasets.lerobot_dataset import LeRobotDataset

# dataset = LeRobotDataset(
#     "panda_drawer_molmoact2_v3",
#     root=Path("datasets/panda_drawer_molmoact2_v3"),
# )

# print(dataset.meta.camera_keys)
# print(dataset.meta.features["observation.state"])
# print(dataset.meta.features["action"])


##VALIDATE DATASET

import numpy as np
import pandas as pd
import sys
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root / "experiments"))

from launch_scripts.data_mixtures import build_molmoact2_panda_drawer

dataset_root = repo_root / "datasets" / "panda_drawer_molmoact2_v3"
dataset = LeRobotDataset(
    "panda_drawer_molmoact2_v3",
    root=dataset_root,
    video_backend="pyav",
)

print("Frames:", len(dataset))
print("Cameras:", dataset.meta.camera_keys)

for index in [0, len(dataset) // 2, len(dataset) - 1]:
    sample = dataset[index]

    state = np.asarray(sample["observation.state"])
    action = np.asarray(sample["action"])

    print(f"\nSample {index}")
    print("State:", state.shape, np.isfinite(state).all())
    print("Action:", action.shape, np.isfinite(action).all())

    for camera in dataset.meta.camera_keys:
        image = np.asarray(sample[camera])
        print(camera, image.shape, image.dtype)

    assert state.shape == (8,)
    assert action.shape == (8,)
    assert np.isfinite(state).all()
    assert np.isfinite(action).all()

print("\nBASIC DATASET CHECK PASSED")


print("\nValidating every state/action row and episode boundary...")
parquet_paths = sorted((dataset_root / "data").glob("*/*.parquet"))
assert parquet_paths, "No parquet files found"

frames = pd.concat(
    [
        pd.read_parquet(
            path,
            columns=[
                "observation.state",
                "action",
                "episode_index",
                "frame_index",
                "index",
                "timestamp",
            ],
        )
        for path in parquet_paths
    ],
    ignore_index=True,
)

assert len(frames) == len(dataset), (len(frames), len(dataset))

for key in ["observation.state", "action"]:
    vectors = np.stack(frames[key].map(lambda value: np.asarray(value, dtype=np.float32)))
    assert vectors.shape == (len(dataset), 8), (key, vectors.shape)
    assert np.isfinite(vectors).all(), f"{key} contains NaN or infinity"
    print(f"{key}: shape={vectors.shape}, min={vectors.min(axis=0)}, max={vectors.max(axis=0)}")

indices = frames["index"].to_numpy()
assert np.array_equal(indices, np.arange(len(frames))), "Global index is not contiguous"

episode_lengths = []
for episode_index, episode in frames.groupby("episode_index", sort=True):
    frame_indices = episode["frame_index"].to_numpy()
    assert np.array_equal(
        frame_indices, np.arange(len(episode))
    ), f"Episode {episode_index} has non-contiguous frame indices"
    assert episode["timestamp"].is_monotonic_increasing, (
        f"Episode {episode_index} has unordered timestamps"
    )
    episode_lengths.append(len(episode))

assert len(episode_lengths) == dataset.meta.total_episodes
assert min(episode_lengths) >= 30, (
    f"Shortest episode has {min(episode_lengths)} frames, below action horizon 30"
)

print(
    f"Episodes: {len(episode_lengths)}, "
    f"shortest={min(episode_lengths)}, longest={max(episode_lengths)}"
)
print("\nFULL NUMERIC AND EPISODE CHECK PASSED")


print("\nValidating MolmoAct2 mixture configuration...")
mixture, metadata_by_tag = build_molmoact2_panda_drawer()

assert mixture == [
    (
        "lerobot:panda_drawer",
        ["lerobot:panda_drawer_molmoact2_v3"],
        1.0,
    )
]

metadata = metadata_by_tag["lerobot:panda_drawer"]
assert metadata["state_keys"] == ["observation.state"]
assert metadata["action_key"] == "action"
assert metadata["camera_keys"] == dataset.meta.camera_keys
assert metadata["action_dim"] == 8
assert metadata["action_horizon"] == 30
assert metadata["n_action_steps"] == 30
assert metadata["control_mode"] == "absolute joint pose"

print("Mixture:", mixture)
print("Metadata:", metadata)
print("\nMOLMOACT2 MIXTURE CHECK PASSED")
