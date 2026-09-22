#!/usr/bin/env python3
"""Inspect RoboMimic HDF5 dataset dtypes, shapes, and action statistics."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


DEFAULT_DATASET = Path(
    "/root/autodl-tmp/robomimic-dataset/lift/low_dim_v15_contact.hdf5"
)


def _json_value(value):
    """Convert NumPy / HDF5 attribute values into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _shape_with_time_axis(dataset):
    return ["T", *dataset.shape[1:]]


def summarize_dataset(dataset_path):
    """Return a JSON-serializable summary for a RoboMimic HDF5 dataset."""
    dataset_path = Path(dataset_path)
    with h5py.File(dataset_path, "r") as dataset:
        demos = dataset["data"]
        demo_names = sorted(demos.keys())
        if not demo_names:
            raise ValueError("Dataset contains no demonstrations")

        first_demo = demos[demo_names[0]]
        first_actions = first_demo["actions"]
        action_dim = first_actions.shape[1]
        action_values = []
        contact_values = []
        lengths = []
        for demo_name in demo_names:
            actions = demos[demo_name]["actions"][()]
            if actions.ndim != 2 or actions.shape[1] != action_dim:
                raise ValueError(f"Inconsistent action shape in {demo_name}: {actions.shape}")
            action_values.append(actions)
            lengths.append(len(actions))
            if action_dim >= 8:
                contact_values.append(actions[:, -1].astype(np.int64))

        all_actions = np.concatenate(action_values, axis=0)
        summary = {
            "path": str(dataset_path.resolve()),
            "root_attributes": {
                key: _json_value(value) for key, value in dataset.attrs.items()
            },
            "num_demos": len(demo_names),
            "total_steps": int(sum(lengths)),
            "trajectory_length": {
                "min": int(min(lengths)),
                "max": int(max(lengths)),
                "mean": float(np.mean(lengths)),
            },
            "actions": {
                "shape": _shape_with_time_axis(first_actions),
                "dtype": str(first_actions.dtype),
                "per_dimension": [
                    {
                        "index": index,
                        "min": float(all_actions[:, index].min()),
                        "max": float(all_actions[:, index].max()),
                        "mean": float(all_actions[:, index].mean()),
                    }
                    for index in range(action_dim)
                ],
            },
            "datasets": {
                name: {
                    "shape": _shape_with_time_axis(value),
                    "dtype": str(value.dtype),
                }
                for name, value in first_demo.items()
                if isinstance(value, h5py.Dataset)
            },
            "observations": {
                name: {
                    "shape": _shape_with_time_axis(value),
                    "dtype": str(value.dtype),
                }
                for name, value in first_demo["obs"].items()
            },
        }
        if contact_values:
            contact = np.concatenate(contact_values)
            summary["contact_info"] = {
                "index": action_dim - 1,
                "dtype": str(first_actions.dtype),
                "counts": {value: int((contact == value).sum()) for value in (0, 1)},
                "ratio_one": float(contact.mean()),
            }
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"HDF5 file to inspect (default: {DEFAULT_DATASET})",
    )
    args = parser.parse_args()
    print(json.dumps(summarize_dataset(args.dataset), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
