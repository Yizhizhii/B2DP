import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from sampler import beta_sample


class RecordingNetwork:
    def __init__(self):
        self.masks = []

    def __call__(self, x, t, labels, mask):
        self.masks.append(mask.detach().clone())
        return torch.zeros_like(x)


class SamplerConditionMaskTests(unittest.TestCase):
    def test_explicit_condition_mask_is_used_at_every_denoising_step(self):
        net = RecordingNetwork()
        labels = torch.zeros(1, 3)
        requested_mask = torch.ones_like(labels, dtype=torch.int)
        beta_sample(
            net,
            torch.full((1, 1, 1), 0.5),
            labels=labels,
            condition_mask=requested_mask,
            num_steps=2,
            eta=10000.0,
            sigmoid_start=10.0,
            sigmoid_end=-13.0,
            sigmoid_power=1.0,
            Scale=0.5,
            Shift=0.4,
        )
        self.assertEqual(len(net.masks), 2)
        self.assertTrue(all(torch.equal(mask, requested_mask) for mask in net.masks))


if __name__ == "__main__":
    unittest.main()
