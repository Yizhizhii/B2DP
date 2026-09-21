import importlib.util
import json
import unittest

import torch
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts/evaluate_robomimic_lift_contact.py"
CONFIG_PATH = PROJECT_ROOT / "configs/evaluate_robomimic_lift_contact_cond.json"


def load_module():
    spec = importlib.util.spec_from_file_location("conditional_contact_evaluator", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ConditionalContactEvaluationConfigTests(unittest.TestCase):
    def test_conditional_evaluation_config_enables_labels_and_has_no_checkpoint(self):
        config = json.loads(CONFIG_PATH.read_text())
        self.assertTrue(config["use_labels"])
        self.assertEqual(config["task"], "RoboMimicLiftContact")
        self.assertIsNone(config["network"])
        self.assertEqual(config["seeds"], "0-99")
        self.assertEqual(config["max_attempts"], 3)

    def test_full_condition_mask_keeps_every_feature(self):
        module = load_module()
        labels = __import__("torch").zeros(1, 53)
        mask = module.full_condition_mask(labels)
        self.assertTrue(__import__("torch").equal(mask, __import__("torch").ones_like(labels, dtype=__import__("torch").int)))

    def test_missing_network_path_is_rejected(self):
        module = load_module()
        with self.assertRaisesRegex(ValueError, "--network"):
            module.resolve_network_path(SimpleNamespace(network=None), None)


if __name__ == "__main__":
    unittest.main()
