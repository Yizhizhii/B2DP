#!/usr/bin/env python3
"""Offline gripper-close timing evaluation for a conditional Lift checkpoint.

Every HDF demonstration supplies its first observation as the condition. The
predicted 64-step plan is compared with that same demonstration's gripper
commands. A predicted 0->1 command matches a target 0->1 command only once
and only when their frame indices differ by at most ``--tolerance``.
"""

import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import dnnlib
import torch

from contact_transition import aggregate_transition_metrics, gripper_transition_f1
from sampler import beta_sample


def load_dataset_class():
    spec = importlib.util.spec_from_file_location(
        "robomimic_lift_dataset", PROJECT_ROOT / "datasets/robomimic_lift_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RoboMimicLiftDataset


def full_condition_mask(labels):
    return torch.ones_like(labels, dtype=torch.int)


def sampling_rng(seed, device):
    """Isolate all stochastic sampler operations for reproducible demo scores."""
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    return torch.random.fork_rng(devices=cuda_devices, enabled=True)


@torch.no_grad()
def predict_gripper(net, dataset, demo_index, seed, opts, sampler_kwargs, device):
    """Generate one plan conditioned on one demonstration's initial observation."""
    with sampling_rng(seed, device):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        latent = torch.rand(
            1, opts.horizon, dataset.observation_dim + dataset.action_dim, device=device
        )
        labels = None
        condition_mask = None
        if opts.use_labels:
            initial_observation = dataset.observations[demo_index, 0]
            labels = dataset.state_normalizer.normalize(
                torch.as_tensor(initial_observation, dtype=torch.float32)
            ).unsqueeze(0).to(device)
            condition_mask = full_condition_mask(labels)
        samples, _ = beta_sample(
            net,
            latent,
            labels,
            condition_mask=condition_mask,
            **sampler_kwargs,
        )
    encoded_actions = samples[0, :, dataset.observation_dim:].cpu()
    return encoded_actions[:, 6:8].argmax(dim=-1)


def evaluate(net, dataset, opts, sampler_kwargs, tolerance, base_seed, max_demos, device):
    total_demos = len(dataset) if max_demos is None else min(int(max_demos), len(dataset))
    if total_demos < 1:
        raise ValueError("at least one demonstration must be evaluated")

    per_demo = []
    metric_rows = []
    for demo_index in range(total_demos):
        seed = int(base_seed + demo_index)
        predicted_gripper = predict_gripper(
            net, dataset, demo_index, seed, opts, sampler_kwargs, device
        )
        target_gripper = torch.as_tensor(dataset.actions[demo_index, :, 6] > 0, dtype=torch.long)
        metrics = gripper_transition_f1(predicted_gripper, target_gripper, tolerance=tolerance)
        metric_rows.append(metrics)
        per_demo.append({"demo_index": demo_index, "seed": seed, **metrics})

    return {
        "metric": "gripper_close_transition_f1",
        "definition": "Predicted and demonstration gripper 0->1 events, greedily matched one-to-one within tolerance frames.",
        "tolerance_frames": int(tolerance),
        "summary": aggregate_transition_metrics(metric_rows),
        "demos": per_demo,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--network", required=True, help="Path to the B2DP EMA checkpoint.")
    parser.add_argument("--outdir", default="robomimic_lift_contact_transition_results")
    parser.add_argument("--tolerance", type=int, default=1, help="Legal matching radius in frames.")
    parser.add_argument("--seed", type=int, default=20260922, help="Base seed; demo i uses seed+i.")
    parser.add_argument("--max-demos", type=int, default=None, help="Evaluate only this many leading HDF demos.")
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available, otherwise CPU.")
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")

    opts = dnnlib.EasyDict(json.loads(Path(args.config).read_text()))
    if opts.task != "RoboMimicLiftContact":
        raise ValueError("Expected task=RoboMimicLiftContact")
    if not opts.use_labels:
        raise ValueError("This offline timing evaluator requires a conditional (use_labels=true) checkpoint")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = load_dataset_class()(data_path=opts.data, horizon=opts.horizon)
    if dataset.action_dim != 9:
        raise ValueError(f"Expected encoded 9-D contact actions, got {dataset.action_dim}")
    with dnnlib.util.open_url(args.network, verbose=True) as handle:
        net = pickle.load(handle)["ema"].to(device).eval()

    sampler_kwargs = {
        key: opts.loss_kwargs[key]
        for key in ("eta", "sigmoid_start", "sigmoid_end", "sigmoid_power", "Scale", "Shift")
    }
    sampler_kwargs["num_steps"] = opts.num_steps
    results = evaluate(
        net,
        dataset,
        opts,
        sampler_kwargs,
        tolerance=args.tolerance,
        base_seed=args.seed,
        max_demos=args.max_demos,
        device=device,
    )
    results["checkpoint"] = str(Path(args.network).resolve())
    results["device"] = str(device)
    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results["summary"], indent=2))
    print(f"Saved transition metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
