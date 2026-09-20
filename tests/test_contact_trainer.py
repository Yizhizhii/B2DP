import unittest

import torch
from torch.utils.data import Dataset

from training.trainer import Trainer


class OneExampleContactDataset(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {
            "x": torch.full((64, 62), float(index)),
            "actions": torch.zeros((64, 9)),
        }


class ContactTrainerTests(unittest.TestCase):
    def test_contact_batch_restarts_after_iterator_exhaustion(self):
        self.assertTrue(hasattr(Trainer, "next_contact_batch"))
        trainer = Trainer.__new__(Trainer)
        trainer.dataset = OneExampleContactDataset()
        trainer.batch_size = 1
        trainer.batch_gpu = 1
        trainer.device = torch.device("cpu")
        trainer.dataloader = trainer._create_contact_dataloader()

        first = trainer.next_contact_batch()
        trainer.next_contact_batch()
        third = trainer.next_contact_batch()

        self.assertEqual(first.shape, (1, 64, 62))
        self.assertTrue(torch.equal(first, third))


if __name__ == "__main__":
    unittest.main()


class ThreeExampleContactDataset(Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {"x": torch.full((1, 1), float(index)), "actions": torch.zeros((1, 9))}


class _FailingOptimizer:
    def zero_grad(self, set_to_none=True):
        raise RuntimeError("expected optimizer failure")


class _ClosingLogger:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class ContactTrainerReviewRegressionTests(unittest.TestCase):
    def test_contact_loader_uses_microbatch_and_drops_incomplete_batch(self):
        trainer = Trainer.__new__(Trainer)
        trainer.dataset = ThreeExampleContactDataset()
        trainer.batch_size = 5
        trainer.batch_gpu = 2
        trainer.device = torch.device("cpu")
        trainer.dataloader = trainer._create_contact_dataloader()

        first = trainer.next_contact_batch()
        second = trainer.next_contact_batch()

        self.assertEqual(first.shape, (2, 1, 1))
        self.assertEqual(second.shape, (2, 1, 1))

    def test_contact_metrics_average_all_accumulation_rounds(self):
        self.assertEqual(Trainer._mean_contact_metrics([2.0, 6.0], [0.25, 0.75]), (4.0, 0.5))

    def test_train_closes_contact_logger_after_training_error(self):
        trainer = Trainer.__new__(Trainer)
        trainer.total_trajs = 1
        trainer.optimizer = _FailingOptimizer()
        trainer.contact_logger = _ClosingLogger()

        with self.assertRaisesRegex(RuntimeError, "expected optimizer failure"):
            trainer.train()

        self.assertTrue(trainer.contact_logger.closed)
