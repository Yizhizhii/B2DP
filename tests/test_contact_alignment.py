import unittest

import torch

from scripts.contact_alignment import close_contact_alignment


class CloseContactAlignmentTests(unittest.TestCase):
    def test_all_closed_steps_align_with_next_contact(self):
        encoded = torch.tensor([[
            [0, 1, 0],  # close at t=0; contact at t=1
            [0, 1, 1],  # close at t=1; contact at t=2
            [1, 0, 1],
        ]], dtype=torch.float32)
        result = close_contact_alignment(encoded)
        self.assertEqual(result["close_count"], 2)
        self.assertEqual(result["aligned_count"], 2)
        self.assertEqual(result["comparable_count"], 2)
        self.assertEqual(result["alignment"], 1.0)

    def test_counts_only_closed_steps_with_next_step_contact(self):
        encoded = torch.tensor([[
            [0, 1, 0],  # close -> next contact: aligned
            [0, 1, 1],  # close -> next no-contact: not aligned
            [1, 0, 0],
            [0, 1, 1],  # final close is not comparable
        ]], dtype=torch.float32)
        result = close_contact_alignment(encoded)
        self.assertEqual(result["close_count"], 2)
        self.assertEqual(result["aligned_count"], 1)
        self.assertEqual(result["comparable_count"], 3)
        self.assertEqual(result["alignment"], 0.5)

    def test_returns_null_alignment_when_no_comparable_close(self):
        encoded = torch.tensor([[[1, 0, 0], [1, 0, 1]]], dtype=torch.float32)
        result = close_contact_alignment(encoded)
        self.assertEqual(result["close_count"], 0)
        self.assertIsNone(result["alignment"])


if __name__ == "__main__":
    unittest.main()
