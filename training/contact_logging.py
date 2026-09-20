"""TensorBoard metrics for contact-augmented RoboMimic Lift training."""

from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class ContactTrainingLogger:
    """Own a TensorBoard writer on rank zero only."""

    def __init__(self, run_dir, enabled, rank, writer_factory=SummaryWriter):
        self.writer = None
        if enabled and rank == 0:
            self.writer = writer_factory(str(Path(run_dir) / "tensorboard"))

    def log(self, step, loss, lr, grad_norm, contact_ratio):
        if self.writer is None:
            return
        self.writer.add_scalar("train/loss", loss, step)
        self.writer.add_scalar("train/lr", lr, step)
        self.writer.add_scalar("train/grad_norm", grad_norm, step)
        self.writer.add_scalar("data/contact_ratio", contact_ratio, step)

    def close(self):
        if self.writer is not None:
            self.writer.close()
