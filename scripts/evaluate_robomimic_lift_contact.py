#!/usr/bin/env python3
"""Evaluate a contact-augmented B2DP RoboMimic Lift checkpoint."""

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

from contact_alignment import close_contact_alignment
from sampler import StackedRandomGenerator, beta_sample, parse_int_list


def load_dataset_class():
    spec = importlib.util.spec_from_file_location(
        "robomimic_lift_dataset", PROJECT_ROOT / "datasets/robomimic_lift_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RoboMimicLiftDataset

def resolve_network_path(opts, network_override):
    """Resolve a CLI checkpoint override, requiring one for conditional configs."""
    network = network_override or getattr(opts, "network", None)
    if not network:
        raise ValueError("Conditional evaluation requires --network PATH")
    return network


def patch_robosuite_joint_address():
    """Work around RoboSuite 1.5.2 membership checks on NumPy joint enums."""
    import mujoco
    from robosuite.utils.binding_utils import MjData, MjModel

    def get_joint_qpos_addr(model, name):
        joint_id = model.joint_name2id(name)
        joint_type = int(model.jnt_type[joint_id])
        joint_addr = model.jnt_qposadr[joint_id]
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            return (joint_addr, joint_addr + 7)
        if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            return (joint_addr, joint_addr + 4)
        if joint_type not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"Unsupported MuJoCo joint type {joint_type} for {name}")
        return joint_addr

    def get_joint_qvel_addr(model, name):
        joint_id = model.joint_name2id(name)
        joint_type = int(model.jnt_type[joint_id])
        joint_addr = model.jnt_dofadr[joint_id]
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            return (joint_addr, joint_addr + 6)
        if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            return (joint_addr, joint_addr + 3)
        if joint_type not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"Unsupported MuJoCo joint type {joint_type} for {name}")
        return joint_addr

    MjModel.get_joint_qpos_addr = get_joint_qpos_addr
    MjModel.get_joint_qvel_addr = get_joint_qvel_addr
    class LegacyMassMatrix:
        def __init__(self, data):
            self.data = data

    original_mj_fullM = mujoco.mj_fullM

    def mj_fullM_compat(model, destination, compact_mass_matrix):
        if isinstance(compact_mass_matrix, LegacyMassMatrix):
            return original_mj_fullM(model, compact_mass_matrix.data._data, destination)
        return original_mj_fullM(model, destination, compact_mass_matrix)

    mujoco.mj_fullM = mj_fullM_compat
    if not hasattr(MjData, "qM"):
        MjData.qM = property(lambda data: LegacyMassMatrix(data))


def full_condition_mask(labels):
    """Keep every initial-observation feature during conditional inference."""
    return torch.ones_like(labels, dtype=torch.int)


def decode_actions(encoded_actions, action_normalizer):
    """Decode model actions into the 7-D action expected by RoboSuite."""
    continuous = action_normalizer.unnormalize(encoded_actions[..., :6])
    gripper = (encoded_actions[..., 6:8].argmax(dim=-1) * 2 - 1).unsqueeze(-1)
    return torch.cat((continuous, gripper), dim=-1)


def run_episode(net, dataset, env, seed, opts, sampler_kwargs, device=None):
    device = device or next(net.parameters()).device
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    max_attempts = int(getattr(opts, "max_attempts", 1))
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one")

    current_state = env.reset()
    initial_observation = torch.as_tensor(current_state).clone()
    total_reward = 0.0
    success = False
    success_attempt = None
    final_height = float(current_state[2])
    close_count = 0
    aligned_count = 0
    comparable_count = 0
    attempts_used = 0

    for attempt_index in range(max_attempts):
        attempts_used += 1
        latent = torch.rand(1, opts.horizon, observation_dim + action_dim, device=device)
        generator = StackedRandomGenerator(device, [seed + attempt_index])
        labels = None
        if opts.use_labels:
            labels = dataset.state_normalizer.normalize(initial_observation).unsqueeze(0).to(device)
        condition_mask = full_condition_mask(labels) if labels is not None else None
        samples, _ = beta_sample(
            net, latent, labels, randn_like=generator.randn_like,
            condition_mask=condition_mask, **sampler_kwargs
        )
        encoded_actions = samples[:, :, observation_dim:].detach().cpu()
        action_metrics = close_contact_alignment(encoded_actions)
        close_count += action_metrics["close_count"]
        aligned_count += action_metrics["aligned_count"]
        comparable_count += action_metrics["comparable_count"]
        actions = decode_actions(encoded_actions, dataset.action_normalizer)[0]

        terminal = False
        for action in actions:
            current_state, reward, done, truncated, info = env.step(action.numpy())
            total_reward += float(reward)
            final_height = float(current_state[2])
            success = bool(info.get("success", False)) or final_height > opts.height_threshold
            if success:
                success_attempt = attempt_index + 1
                break
            if done or truncated:
                terminal = True
                break
        if success or terminal:
            break

    return {
        "seed": int(seed),
        "close_count": close_count,
        "aligned_count": aligned_count,
        "comparable_count": comparable_count,
        "alignment": aligned_count / close_count if close_count else None,
        "total_reward": total_reward,
        "success": success,
        "success_attempt": success_attempt,
        "attempts_used": attempts_used,
        "final_object_height": final_height,
    }


def summarize(episodes):
    close_count = sum(item["close_count"] for item in episodes)
    aligned_count = sum(item["aligned_count"] for item in episodes)
    comparable_count = sum(item["comparable_count"] for item in episodes)
    return {
        "episodes": len(episodes),
        "success_rate": sum(item["success"] for item in episodes) / len(episodes),
        "first_plan_success_rate": sum(item.get("success_attempt") == 1 for item in episodes) / len(episodes),
        "replanned_success_rate": sum(
            item.get("success_attempt") is not None and item["success_attempt"] > 1
            for item in episodes
        ) / len(episodes),
        "mean_attempts_used": sum(item.get("attempts_used", 1) for item in episodes) / len(episodes),
        "mean_reward": sum(item["total_reward"] for item in episodes) / len(episodes),
        "close_count": close_count,
        "aligned_count": aligned_count,
        "comparable_count": comparable_count,
        "close_rate": close_count / comparable_count if comparable_count else None,
        "close_contact_alignment": aligned_count / close_count if close_count else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--network", default=None, help="Override the checkpoint path from the config.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without RoboSuite rollout.")
    args = parser.parse_args()
    opts = dnnlib.EasyDict(json.loads(Path(args.config).read_text()))
    if opts.task != "RoboMimicLiftContact":
        raise ValueError("Expected task=RoboMimicLiftContact")

    dataset = load_dataset_class()(data_path=opts.data, horizon=opts.horizon)
    if dataset.action_dim != 9:
        raise ValueError(f"Expected 9-D contact actions, got {dataset.action_dim}")
    if args.dry_run:
        print(f"Validated contact evaluator: observation_dim={dataset.observation_dim}, action_dim={dataset.action_dim}")
        return
    network_path = resolve_network_path(opts, args.network)
    try:
        patch_robosuite_joint_address()
        from environments.RoboMimicLift.robomimic_lift import RoboMimicLiftEnv
    except ModuleNotFoundError as exc:
        raise RuntimeError("RoboSuite is required for Lift rollout evaluation. Install robosuite in this Python environment.") from exc
    with dnnlib.util.open_url(network_path, verbose=True) as handle:
        net = pickle.load(handle)["ema"].to(torch.device("cuda")).eval()

    sampler_kwargs = {
        key: opts.loss_kwargs[key]
        for key in ("eta", "sigmoid_start", "sigmoid_end", "sigmoid_power", "Scale", "Shift")
    }
    sampler_kwargs["num_steps"] = opts.num_steps
    env = RoboMimicLiftEnv()
    episodes = [run_episode(net, dataset, env, seed, opts, sampler_kwargs) for seed in parse_int_list(opts.seeds)]
    env.close()
    results = {"summary": summarize(episodes), "episodes": episodes}
    output_dir = Path(opts.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results["summary"], indent=2))
    print(f"Saved episode metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
