import importlib.util
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/inspect_robomimic_dataset.py"
DATASET_PATH = Path("/root/autodl-tmp/robomimic-dataset/lift/low_dim_v15_contact.hdf5")


class InspectRoboMimicDatasetTests(unittest.TestCase):
    def test_summary_reports_shapes_dtypes_and_contact_distribution(self):
        self.assertTrue(SCRIPT_PATH.is_file(), "dataset inspection script must exist")
        spec = importlib.util.spec_from_file_location("inspect_dataset", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        summary = module.summarize_dataset(DATASET_PATH)

        self.assertEqual(summary["num_demos"], 200)
        self.assertEqual(summary["actions"]["shape"], ["T", 8])
        self.assertEqual(summary["actions"]["dtype"], "float64")
        self.assertEqual(summary["contact_info"]["counts"].keys(), {0, 1})
        self.assertEqual(
            sum(summary["contact_info"]["counts"].values()), summary["total_steps"]
        )
        self.assertIn("object", summary["observations"])


if __name__ == "__main__":
    unittest.main()
