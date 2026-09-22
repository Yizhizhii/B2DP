import importlib.util
import json
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "datasets/robomimic_lift_dataset.py"
SPEC = importlib.util.spec_from_file_location("robomimic_lift_dataset", MODULE_PATH)
robomimic_lift_dataset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(robomimic_lift_dataset)


class RoboMimicLiftPathTests(unittest.TestCase):
    def test_project_relative_dataset_path_is_resolved_from_project_root(self):
        self.assertTrue(
            hasattr(robomimic_lift_dataset, "resolve_dataset_path"),
            "robomimic_lift_dataset must expose resolve_dataset_path",
        )

        project_root = Path(__file__).resolve().parents[1]

        resolved = robomimic_lift_dataset.resolve_dataset_path(
            "datasets/lift/lift/ph/low_dim_v15.hdf5"
        )

        self.assertEqual(
            resolved,
            project_root / "datasets/lift/lift/ph/low_dim_v15.hdf5",
        )


    def test_training_config_uses_a_project_relative_dataset_path(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/train_robomimic_lift.json"
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)

        self.assertEqual(config["data"], "datasets/lift/lift/ph/low_dim_v15.hdf5")

    def test_evaluation_config_uses_portable_lift_paths_and_task_name(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/evaluate_robomimic.json"
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)

        self.assertEqual(config["data"], "datasets/lift/lift/ph/low_dim_v15.hdf5")
        self.assertEqual(config["network"], "train_robomimic_lift/network-snapshot-004377.pkl")
        self.assertEqual(config["task"], "RoboMimicLift")

    def test_evaluation_script_resolves_its_own_project_root_and_target(self):
        script_path = Path(__file__).resolve().parents[1] / "evaluate.sh"
        script = script_path.read_text(encoding="utf-8")

        self.assertIn("BASH_SOURCE[0]", script)
        self.assertIn("scripts/evaluate_tasks/evaluate_robomimic_lift.py", script)

    def test_training_script_resolves_its_own_project_root(self):
        script_path = Path(__file__).resolve().parents[1] / "train.sh"
        script = script_path.read_text(encoding="utf-8")

        self.assertIn("BASH_SOURCE[0]", script)

    def test_absolute_dataset_path_is_preserved(self):
        absolute_path = Path("/tmp/lift.hdf5")

        self.assertEqual(
            robomimic_lift_dataset.resolve_dataset_path(absolute_path), absolute_path
        )

    def test_missing_dataset_reports_resolved_path_and_remediation(self):
        with self.assertRaisesRegex(
            FileNotFoundError,
            "Set data to an absolute path or a path relative to the B2DP project root",
        ) as error:
            robomimic_lift_dataset.RoboMimicLiftDataset("datasets/lift/missing.hdf5")

        self.assertIn("/datasets/lift/missing.hdf5", str(error.exception))

if __name__ == "__main__":
    unittest.main()
