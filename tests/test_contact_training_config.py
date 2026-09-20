import json
import unittest
from pathlib import Path


class ContactTrainingConfigTests(unittest.TestCase):
    def test_config_selects_dataset_and_tensorboard(self):
        config_path = (
            Path(__file__).resolve().parents[1]
            / "configs/train_robomimic_lift_contact.json"
        )
        self.assertTrue(config_path.is_file(), "contact training config must exist")
        config = json.loads(config_path.read_text())

        self.assertEqual(config["Task"], "RoboMimicLiftContact")
        self.assertEqual(
            config["data"], "../robomimic-dataset/lift/low_dim_v15_contact.hdf5"
        )
        self.assertTrue(config["tensorboard"])


if __name__ == "__main__":
    unittest.main()
