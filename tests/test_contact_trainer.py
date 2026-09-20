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
        trainer.device = torch.device("cpu")
        trainer.dataloader = trainer._create_contact_dataloader()

        first = trainer.next_contact_batch()
        trainer.next_contact_batch()
        third = trainer.next_contact_batch()

        self.assertEqual(first.shape, (1, 64, 62))
        self.assertTrue(torch.equal(first, third))


if __name__ == "__main__":
    unittest.main()
