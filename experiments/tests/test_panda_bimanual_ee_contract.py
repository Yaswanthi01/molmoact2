import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "experiments" / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load_prepare_module():
    path = SCRIPTS / "prepare_panda_cup_bimanual_dataset.py"
    spec = importlib.util.spec_from_file_location("prepare_panda_cup_bimanual_dataset", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PandaBimanualEEContractTest(unittest.TestCase):
    def test_prepare_recomputes_consistent_ee_state_and_action_from_joints(self):
        module = _load_prepare_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            output = root / "output"
            (source / "data" / "chunk-000").mkdir(parents=True)
            (source / "meta").mkdir()
            for key in module.CAMERA_KEYS:
                video = source / "videos" / key / "chunk-000" / "file-000.mp4"
                video.parent.mkdir(parents=True)
                video.touch()

            features = {}
            for key in (*module.STATE_SOURCE_KEYS, *module.ACTION_SOURCE_KEYS):
                dim = 7 if key.endswith("joint_pos") else 1
                features[key] = {"shape": [dim], "dtype": "float32"}
            for side in ("left", "right"):
                for prefix in (f"observation.proprio.{side}", f"action.{side}"):
                    features[f"{prefix}.ee_pos"] = {"shape": [3], "dtype": "float32"}
                    features[f"{prefix}.ee_rot"] = {"shape": [4], "dtype": "float32"}
            for key in module.CAMERA_KEYS:
                features[key] = {"shape": [3, 2, 2], "dtype": "video"}
            info = {"codebase_version": "v3.0", "features": features}
            (source / "meta" / "info.json").write_text(json.dumps(info))
            (source / "meta" / "stats.json").write_text("{}")

            row = {}
            for side in ("left", "right"):
                row[f"observation.proprio.{side}.joint_pos"] = np.zeros(7, dtype=np.float32)
                row[f"observation.proprio.{side}.gripper"] = np.array([0.25], dtype=np.float32)
                row[f"observation.proprio.{side}.ee_pos"] = np.full(3, 99.0, dtype=np.float32)
                row[f"observation.proprio.{side}.ee_rot"] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                row[f"action.{side}.joint_pos"] = np.full(7, 0.1, dtype=np.float32)
                row[f"action.{side}.gripper"] = np.array([0.75], dtype=np.float32)
                row[f"action.{side}.ee_pos"] = np.full(3, -99.0, dtype=np.float32)
                row[f"action.{side}.ee_rot"] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            pd.DataFrame([row]).to_parquet(source / "data" / "chunk-000" / "file-000.parquet")

            module.prepare(
                source,
                output,
                overwrite=False,
                symlink_videos=False,
                urdf_path=module.DEFAULT_URDF,
            )

            prepared = pd.read_parquet(output / "data" / "chunk-000" / "file-000.parquet")
            state = np.asarray(prepared.iloc[0]["observation.state"])
            action = np.asarray(prepared.iloc[0]["action"])
            self.assertEqual(state.shape, (30,))
            self.assertEqual(action.shape, (16,))
            self.assertTrue(np.allclose(state[0:7], 0.0))
            self.assertAlmostEqual(float(state[7]), 0.25)
            self.assertAlmostEqual(float(action[7]), 0.75)
            self.assertTrue(np.allclose(action[8:15], action[0:7]))
            self.assertAlmostEqual(float(action[15]), 0.75)

            prepared_info = json.loads((output / "meta" / "info.json").read_text())
            self.assertEqual(prepared_info["features"]["observation.state"]["shape"], [30])
            self.assertEqual(prepared_info["features"]["action"]["shape"], [16])

            prepared_stats = json.loads((output / "meta" / "stats.json").read_text())
            self.assertNotIn("names", prepared_stats["observation.state"])
            self.assertNotIn("names", prepared_stats["action"])

    def test_mixture_declares_absolute_bimanual_ee_actions(self):
        launch_scripts = REPO_ROOT / "experiments"
        sys.path.insert(0, str(launch_scripts))
        from launch_scripts.data_mixtures import build_molmoact2_panda_cup_bimanual

        mixture, metadata_by_tag = build_molmoact2_panda_cup_bimanual()
        self.assertEqual(
            mixture[0][1],
            ["lerobot:kitalr/panda_cup_task_bimanual_ee_consistent_v3"],
        )
        metadata = metadata_by_tag["lerobot:panda_cup_bimanual"]
        self.assertEqual(metadata["action_dim"], 16)
        self.assertEqual(
            metadata["control_mode"],
            "absolute bimanual end-effector pose with current EE poses in state",
        )


if __name__ == "__main__":
    unittest.main()
