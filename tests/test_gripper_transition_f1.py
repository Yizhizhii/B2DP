import unittest

import torch

from scripts.contact_transition import (
    aggregate_transition_metrics,
    extract_close_transitions,
    gripper_transition_f1,
)


class GripperTransitionF1Tests(unittest.TestCase):
    def test_extracts_only_open_to_close_transitions(self):
        gripper = torch.tensor([0, 0, 1, 1, 0, 1, 0])
        self.assertEqual(extract_close_transitions(gripper), [2, 5])

    def test_one_frame_tolerance_matches_each_target_only_once(self):
        predicted = torch.tensor([0, 0, 1, 1, 0, 1])  # transitions: 2, 5
        target = torch.tensor([0, 1, 1, 1, 0, 0])     # transition: 1

        result = gripper_transition_f1(predicted, target, tolerance=1)

        self.assertEqual(result["predicted_transitions"], [2, 5])
        self.assertEqual(result["target_transitions"], [1])
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 0)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_returns_undefined_f1_when_neither_sequence_closes(self):
        result = gripper_transition_f1(torch.zeros(4), torch.zeros(4), tolerance=1)

        self.assertEqual(result["true_positives"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["false_negatives"], 0)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])

    def test_aggregate_uses_micro_counts_across_demos(self):
        first = gripper_transition_f1(torch.tensor([0, 1]), torch.tensor([0, 1]))
        second = gripper_transition_f1(torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 0, 0]))

        summary = aggregate_transition_metrics([first, second])

        self.assertEqual(summary["true_positives"], 1)
        self.assertEqual(summary["false_positives"], 2)
        self.assertEqual(summary["false_negatives"], 0)
        self.assertAlmostEqual(summary["precision"], 1 / 3)
        self.assertEqual(summary["recall"], 1.0)
        self.assertEqual(summary["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
