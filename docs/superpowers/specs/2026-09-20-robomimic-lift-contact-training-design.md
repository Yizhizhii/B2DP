# RoboMimic Lift Contact Training Design

## Goal

Train B2DP on `low_dim_v15_contact.hdf5` and record loss monitoring in
TensorBoard without changing the source dataset. The training path must treat
the new contact signal as distinct from the gripper command.

## Data representation

The source HDF5 actions have eight raw dimensions:

1. six continuous end-effector controls;
2. one binary gripper command (`-1` or `1`);
3. one binary `contact_info` value (`0` or `1`).

`RoboMimicLiftDataset` will support both legacy seven-dimensional actions and
the new eight-dimensional schema. For the contact schema, its model-facing
action tensor will contain nine dimensions: six normalized continuous controls,
a two-class one-hot gripper representation, and one unchanged binary contact
value. The corresponding B2DP trajectory dimension is `observation_dim + 9`.

## Training entry point

Add `scripts/train_robomimic_lift_contact.py` and a dedicated JSON config. The
config uses the generated data file through a project-relative path:
`../robomimic-dataset/lift/low_dim_v15_contact.hdf5`. It creates runs under
`train_robomimic_lift_contact/` and retains the existing DiT, beta-diffusion,
EMA, snapshots, distributed launch, and resume behavior supplied by `Trainer`.

## Trainer integration

Extend `Trainer` with a `RoboMimicLiftContact` data branch:

- create a shuffled, pinned-memory DataLoader from the dataset;
- use each batch's normalized `x` tensor as the trajectory input;
- use `None` for labels when `cond` is false;
- renew the iterator on exhaustion;
- preserve the existing gradient accumulation, optimizer, EMA, and snapshot
  flow.

This branch is separate from legacy Lift behavior to avoid changing semantics
for existing seven-dimensional checkpoints.

## TensorBoard contract

When enabled by the contact config, rank zero creates
`<run_dir>/tensorboard`. After every optimizer step it writes:

- `train/loss` — the unscaled mean loss for the batch;
- `train/lr` — current optimizer learning rate;
- `train/grad_norm` — global L2 gradient norm after accumulation;
- `data/contact_ratio` — mean contact value in the batch's final model action
  dimension.

The writer is closed in a `finally` block. Other distributed ranks never write
event files.

## Error handling and validation

The contact dataset loader rejects action shapes other than `(T, 7)` or
`(T, 8)`, and validates that the contact column is binary. Tests cover action
encoding, the contact training batch path, and TensorBoard writer calls using a
test writer. A CPU-free dry-run validates configuration and dimensions; a
short GPU smoke run remains optional because the repository's Trainer defaults
to CUDA and distributed initialization.

## Non-goals

This change does not alter robosuite evaluation or translate generated contact
values back into environment actions. Evaluation changes can be designed after
the contact-trained checkpoint exists.
