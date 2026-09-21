import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts/evaluate_robomimic_lift_contact.py"


def load_module():
    spec = importlib.util.spec_from_file_location("conditional_contact_replanner", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IdentityNormalizer:
    def normalize(self, value):
        return value.float()


class FakeDataset:
    observation_dim = 53
    action_dim = 9
    state_normalizer = IdentityNormalizer()
    action_normalizer = None


class FakeNet:
    def parameters(self):
        return iter([torch.empty(0)])


class ScriptedEnv:
    def __init__(self, states):
        self.states = list(states)
        self.step_count = 0
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1
        return self.states[0].clone()

    def step(self, action):
        self.step_count += 1
        current_state = self.states[self.step_count].clone()
        return current_state, float(current_state[2] > 0.85), False, False, {"success": False}


def state(height, marker):
    value = torch.full((53,), float(marker))
    value[2] = height
    return value


def sampler_kwargs():
    return {
        "num_steps": 1,
        "eta": 10000.0,
        "sigmoid_start": 10.0,
        "sigmoid_end": -13.0,
        "sigmoid_power": 1.0,
        "Scale": 0.5,
        "Shift": 0.4,
    }


class ConditionalContactReplanningTests(unittest.TestCase):
    def test_failure_replans_from_latest_environment_observation(self):
        module = load_module()
        labels = []

        def fake_beta_sample(net, latent, condition, **kwargs):
            labels.append(condition.detach().cpu().clone())
            return torch.zeros(1, 2, 62), None

        env = ScriptedEnv([
            state(0.82, 1), state(0.82, 2), state(0.82, 3), state(0.86, 4),
        ])
        opts = SimpleNamespace(horizon=2, use_labels=True, height_threshold=0.85, max_attempts=3)
        with patch.object(module, "beta_sample", fake_beta_sample), patch.object(
            module, "decode_actions", return_value=torch.zeros(1, 2, 7)
        ):
            result = module.run_episode(
                FakeNet(), FakeDataset(), env, 7, opts, sampler_kwargs(), device=torch.device("cpu")
            )

        self.assertEqual(env.reset_count, 1)
        self.assertEqual(result["attempts_used"], 2)
        self.assertEqual(result["success_attempt"], 2)
        self.assertTrue(result["success"])
        self.assertEqual(len(labels), 2)
        self.assertTrue(torch.equal(labels[0][0], state(0.82, 1)))
        self.assertTrue(torch.equal(labels[1][0], state(0.82, 3)))

    def test_summary_separates_first_and_replanned_successes(self):
        module = load_module()
        summary = module.summarize([
            {"success": True, "success_attempt": 1, "attempts_used": 1, "total_reward": 2.0, "close_count": 1, "aligned_count": 1, "comparable_count": 1},
            {"success": True, "success_attempt": 2, "attempts_used": 2, "total_reward": 2.0, "close_count": 1, "aligned_count": 1, "comparable_count": 1},
            {"success": False, "success_attempt": None, "attempts_used": 3, "total_reward": 0.0, "close_count": 0, "aligned_count": 0, "comparable_count": 1},
        ])
        self.assertEqual(summary["first_plan_success_rate"], 1 / 3)
        self.assertEqual(summary["replanned_success_rate"], 1 / 3)
        self.assertEqual(summary["mean_attempts_used"], 2.0)

    def test_three_failed_plans_are_required_before_episode_failure(self):
        module = load_module()
        calls = []

        def fake_beta_sample(net, latent, condition, **kwargs):
            calls.append(condition)
            return torch.zeros(1, 1, 62), None

        env = ScriptedEnv([state(0.82, index) for index in range(4)])
        opts = SimpleNamespace(horizon=1, use_labels=True, height_threshold=0.85, max_attempts=3)
        with patch.object(module, "beta_sample", fake_beta_sample), patch.object(
            module, "decode_actions", return_value=torch.zeros(1, 1, 7)
        ):
            result = module.run_episode(
                FakeNet(), FakeDataset(), env, 9, opts, sampler_kwargs(), device=torch.device("cpu")
            )

        self.assertFalse(result["success"])
        self.assertEqual(result["attempts_used"], 3)
        self.assertIsNone(result["success_attempt"])
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
