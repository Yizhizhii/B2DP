import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/train_robomimic_lift_contact_cond.py"


def load_module():
    spec = importlib.util.spec_from_file_location("conditional_contact_train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VALID_OPTIONS = dict(eta=10000.0, sigmoid_start=10.0, sigmoid_end=-13.0, sigmoid_power=1.0, Scale=0.5, Shift=0.4, lossType="KLUB", lr=1e-4, duration=1, ema=0.5, batch=1, batch_gpu=None, ls=1.0, bench=True, tick=1, snap=1, dump=1, seed=42)


class ConditionalContactTrainingConfigTests(unittest.TestCase):
    def test_conditional_config_selects_initial_observation_conditioning(self):
        config = json.loads((ROOT / "configs/train_robomimic_lift_contact_cond.json").read_text())
        self.assertEqual(config["Task"], "RoboMimicLiftContact")
        self.assertTrue(config["contact_conditioning"])
        self.assertEqual(config["outdir"], "train_robomimic_lift_contact_cond")
        self.assertEqual(config["data"], "../robomimic-dataset/lift/low_dim_v15_contact.hdf5")

    def test_conditional_builder_requires_53_observation_and_9_action_dims(self):
        module = load_module()
        with self.assertRaisesRegex(ValueError, "53 observation"):
            module.build_training_config(SimpleNamespace(**VALID_OPTIONS), SimpleNamespace(observation_dim=52, action_dim=9))


if __name__ == "__main__":
    unittest.main()
