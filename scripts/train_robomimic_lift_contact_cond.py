#!/usr/bin/env python3
"""Train conditional open-loop B2DP on contact-augmented RoboMimic Lift."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dnnlib
import torch

import importlib.util

DATASET_SPEC = importlib.util.spec_from_file_location(
    "robomimic_lift_dataset", PROJECT_ROOT / "datasets/robomimic_lift_dataset.py"
)
DATASET_MODULE = importlib.util.module_from_spec(DATASET_SPEC)
DATASET_SPEC.loader.exec_module(DATASET_MODULE)
RoboMimicLiftDataset = DATASET_MODULE.RoboMimicLiftDataset
from torch_utils import distributed as dist
from training.trainer import Trainer


def build_training_config(opts, dataset):
    if dataset.observation_dim != 53:
        raise ValueError(f"Conditional contact training requires 53 observation dimensions, got {dataset.observation_dim}")
    if dataset.action_dim != 9:
        raise ValueError(
            f"Contact training requires 9 encoded action dimensions, got {dataset.action_dim}"
        )

    config = dnnlib.EasyDict()
    config.network_kwargs = dnnlib.EasyDict(
        x_dim=dataset.observation_dim + dataset.action_dim,
        attr_dim=dataset.observation_dim,
        d_model=384,
        n_heads=6,
        depth=12,
        dropout=0.1,
    )
    config.loss_kwargs = dnnlib.EasyDict(
        class_name="training.loss.BetaDiffLoss",
        eta=opts.eta,
        sigmoid_start=opts.sigmoid_start,
        sigmoid_end=opts.sigmoid_end,
        sigmoid_power=opts.sigmoid_power,
        Scale=opts.Scale,
        Shift=opts.Shift,
        lossType=opts.lossType,
    )
    config.optimizer_kwargs = dnnlib.EasyDict(
        class_name="torch.optim.Adam", lr=opts.lr, betas=[0.9, 0.999], eps=1e-8
    )
    config.total_duration = max(int(opts.duration * 15000), 1)
    config.ema_halflife = int(opts.ema * 1000)
    config.batch_size = opts.batch
    config.batch_gpu = opts.batch_gpu
    config.loss_scaling = opts.ls
    config.cudnn_benchmark = opts.bench
    config.duration_per_tick = opts.tick
    config.snapshot_ticks = opts.snap
    config.state_dump_ticks = opts.dump
    config.seed = opts.seed
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON training configuration")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without training")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as config_file:
        opts = dnnlib.EasyDict(json.load(config_file))
    if opts.Task != "RoboMimicLiftContact":
        raise ValueError(f"Expected Task=RoboMimicLiftContact, got {opts.Task}")

    dataset = RoboMimicLiftDataset(data_path=opts.data, horizon=opts.H)
    config = build_training_config(opts, dataset)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return

    dist.init()
    trainer = Trainer(
        task_name="RoboMimicLiftContact",
        dataset=dataset,
        horizon=opts.H,
        run_dir=opts.outdir,
        tensorboard=opts.tensorboard,
        contact_conditioning=opts.contact_conditioning,
        **config,
    )
    trainer.train()
    if dist.get_rank() == 0:
        print(f"TensorBoard: tensorboard --logdir {trainer.run_dir}/tensorboard")


if __name__ == "__main__":
    main()
