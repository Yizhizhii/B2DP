import importlib.util
import unittest
from pathlib import Path

import h5py
import numpy as np


DATASET_MODULE_PATH = Path(__file__).resolve().parents[1] / "datasets/robomimic_lift_dataset.py"
CONTACT_DATASET_PATH = Path(
    "/root/autodl-tmp/robomimic-dataset/lift/low_dim_v15_contact.hdf5"
)


def load_lift_dataset_class():
    spec = importlib.util.spec_from_file_location("robomimic_lift_dataset", DATASET_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RoboMimicLiftDataset


class ContactActionEncodingTests(unittest.TestCase):
    def test_contact_actions_keep_contact_and_encode_gripper(self):
        dataset = load_lift_dataset_class()(CONTACT_DATASET_PATH)
        encoded = dataset.actions_normalized.numpy()

        self.assertEqual(encoded.shape[-1], 9)
        self.assertTrue(
            np.array_equal(
                encoded[..., 6:8].argmax(axis=-1) * 2 - 1,
                dataset.actions[..., 6],
            )
        )
        self.assertTrue(np.array_equal(encoded[..., 8], dataset.actions[..., 7]))

    def test_contact_actions_must_be_binary(self):
        fixture_path = Path(self._testMethodName + ".hdf5")
        try:
            with h5py.File(fixture_path, "w") as dataset:
                demo = dataset.create_group("data").create_group("demo_0")
                obs = demo.create_group("obs")
                obs.create_dataset("object", data=np.zeros((1, 1), dtype=np.float32))
                demo.create_dataset("actions", data=np.array([[0, 0, 0, 0, 0, 0, -1, 0.5]]))
                demo.create_dataset("states", data=np.zeros((1, 1), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "contact_info"):
                load_lift_dataset_class()(fixture_path)
        finally:
            fixture_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
