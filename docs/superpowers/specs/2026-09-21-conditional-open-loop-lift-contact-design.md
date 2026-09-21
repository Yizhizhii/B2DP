# Conditional open-loop RoboMimic Lift contact training

## Goal

Train a new B2DP policy that conditions each generated 64-step Lift trajectory on
its initial 53-dimensional robot observation. At inference, the policy receives
the observation returned by `env.reset()`, generates one complete action sequence,
and executes that sequence open loop. The existing contact-augmented dataset and
unconditional checkpoints remain unchanged.

## Data and condition

The contact dataset already returns normalized observations with shape
`[batch, 64, 53]` and trajectories with shape `[batch, 64, 62]` (`53` observation
channels plus `9` encoded action channels). For each training item, the condition
is exactly `observations[:, 0, :]`, with shape `[batch, 53]`. It uses the
existing dataset state normalizer and must not be renormalized.

The training loss receives this condition as `labels`. The existing `BetaDiffLoss`
performs classifier-free condition masking; no extra masking logic is added.

## Model and training

A new conditional configuration creates `DiT1d` with `x_dim=62` and
`attr_dim=53`. The contact trainer keeps the same contact-aware 9-D action
encoding, TensorBoard metrics, microbatch handling, and duration semantics.

Add a `contact_conditioning` flag to Trainer. For the Lift-contact task, it
causes contact batches to provide both `x` and `observations[:, 0, :]`; when
false, legacy unconditional behavior remains unchanged. The conditional entry
point passes `contact_conditioning=true` and uses a new output directory
`train_robomimic_lift_contact_cond`.

The conditional checkpoint is incompatible with the existing unconditional
checkpoint because `attr_dim` changes from `None` to `53`; training starts from
random initialization.

## Evaluation

A new conditional evaluation configuration points to the conditional run output
and sets `use_labels=true`. Each episode normalizes the current observation
returned by `env.reset()`, passes it to the sampler as the 53-D condition, then
executes the complete decoded 64-step action sequence without replanning.

The evaluator retains the 100-episode success measurement and the predicted
`close_contact_alignment = P(contact[t+1]=1 | gripper_close[t])` metric. It
continues to write aggregate and per-episode results to `metrics.json`.

## Validation

Tests must prove:

- a conditional contact batch exposes a `[batch, 53]` condition equal to its
  first normalized observation;
- a conditional config builds a network with `attr_dim=53`;
- an unconditional contact batch still yields no condition;
- training and evaluation config files select the contact dataset, conditional
  flag, and separate output locations.

Run the complete unit-test suite, conditional training dry-run, conditional
evaluation dry-run, and a bounded one-trajectory CUDA training smoke before
claiming completion.
