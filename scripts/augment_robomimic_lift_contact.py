#!/usr/bin/env python3
"""Append a two-finger cube-contact label to RoboMimic Lift actions."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import mujoco
import numpy as np


LEFT_FINGER_PAD = "gripper0_right_finger1_pad_collision"
RIGHT_FINGER_PAD = "gripper0_right_finger2_pad_collision"
CUBE_GEOM = "cube_g0"


def contact_label(contact_pairs):
    """Return 1 only when both finger pads contact the cube."""
    cube_contacts = {
        geom_a if geom_b == CUBE_GEOM else geom_b
        for geom_a, geom_b in contact_pairs
        if CUBE_GEOM in (geom_a, geom_b)
    }
    return int(
        LEFT_FINGER_PAD in cube_contacts and RIGHT_FINGER_PAD in cube_contacts
    )


def split_mujoco_state(state, nq, nv):
    """Split RoboMimic stored [qpos, qvel] simulator state."""
    state = np.asarray(state)
    expected_size = nq + nv
    if state.shape == (expected_size + 1,):
        state = state[1:]  # RoboMimic MjSimState stores time first.
    elif state.shape != (expected_size,):
        raise ValueError(
            f"Stored state shape {state.shape} does not match ({expected_size},) "
            f"or ({expected_size + 1},) with a time prefix"
        )
    return state[:nq], state[nq:]


def stripped_model_xml(model_xml):
    """Remove unavailable mesh assets while retaining collision-relevant bodies."""
    root = ET.fromstring(model_xml)
    for asset in root.findall("asset"):
        root.remove(asset)

    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and "mesh" in child.attrib:
                parent.remove(child)
                continue
            if child.tag == "geom":
                child.attrib.pop("material", None)
    return ET.tostring(root, encoding="unicode")


def state_contact_labels(model_xml, states):
    """Replay stored MuJoCo states and return one contact label per state."""
    model = mujoco.MjModel.from_xml_string(stripped_model_xml(model_xml))
    data = mujoco.MjData(model)
    labels = np.zeros(len(states), dtype=np.uint8)
    for index, state in enumerate(states):
        qpos, qvel = split_mujoco_state(state, model.nq, model.nv)
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(model, data)
        pairs = []
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            pairs.append(
                (
                    mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
                    ),
                    mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
                    ),
                )
            )
        labels[index] = contact_label(pairs)
    return labels


def copy_with_contact(source_path, output_path):
    """Copy source HDF5 and replace every (T, 7) actions array with (T, 8)."""
    source_path = Path(source_path)
    output_path = Path(output_path)
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from the source path")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")

    with h5py.File(source_path, "r") as source, h5py.File(output_path, "w") as output:
        for key, value in source.attrs.items():
            output.attrs[key] = value
        source.copy("data", output)
        output.attrs["contact_info_definition"] = (
            "1 iff both Panda finger pad collision geoms contact cube_g0; else 0"
        )

        for demo_name, demo in output["data"].items():
            source_demo = source["data"][demo_name]
            actions = demo["actions"][()]
            if actions.ndim != 2 or actions.shape[1] != 7:
                raise ValueError(f"{demo_name} actions must have shape (T, 7), got {actions.shape}")
            labels = state_contact_labels(
                source_demo.attrs["model_file"], source_demo["states"][()]
            )
            if len(labels) != len(actions):
                raise ValueError(f"{demo_name} has mismatched states and actions lengths")

            augmented_actions = np.concatenate(
                [actions, labels.astype(actions.dtype)[:, None]], axis=1
            )
            del demo["actions"]
            contact_dataset = demo.create_dataset("actions", data=augmented_actions)
            contact_dataset.attrs["contact_info_index"] = 7
            contact_dataset.attrs["contact_info_definition"] = output.attrs[
                "contact_info_definition"
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    copy_with_contact(args.source, args.output)


if __name__ == "__main__":
    main()
