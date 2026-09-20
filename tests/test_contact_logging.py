import importlib.util
import unittest
from pathlib import Path


class RecordingWriter:
    def __init__(self):
        self.scalars = []
        self.closed = False

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, value, step))

    def close(self):
        self.closed = True


class ContactTrainingLoggerTests(unittest.TestCase):
    def test_rank_zero_writes_expected_scalars(self):
        self.assertIsNotNone(importlib.util.find_spec("training.contact_logging"))
        from training.contact_logging import ContactTrainingLogger

        writer = RecordingWriter()
        logger = ContactTrainingLogger(
            Path("test-run"), True, 0, writer_factory=lambda _: writer
        )
        logger.log(12, 0.25, 1e-4, 3.0, 0.16)
        logger.close()

        self.assertEqual(
            writer.scalars,
            [
                ("train/loss", 0.25, 12),
                ("train/lr", 1e-4, 12),
                ("train/grad_norm", 3.0, 12),
                ("data/contact_ratio", 0.16, 12),
            ],
        )
        self.assertTrue(writer.closed)

    def test_nonzero_rank_does_not_create_writer(self):
        self.assertIsNotNone(importlib.util.find_spec("training.contact_logging"))
        from training.contact_logging import ContactTrainingLogger

        def fail_if_called(_):
            raise AssertionError("nonzero rank must not create a writer")

        logger = ContactTrainingLogger(Path("test-run"), True, 1, fail_if_called)
        self.assertIsNone(logger.writer)
        logger.close()


if __name__ == "__main__":
    unittest.main()
