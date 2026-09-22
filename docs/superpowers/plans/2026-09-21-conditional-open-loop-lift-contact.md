# Conditional Open-Loop Lift Contact Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and evaluate a new RoboMimic Lift contact model conditioned on the initial normalized 53-D observation while retaining full-horizon open-loop execution.

**Architecture:** The existing contact dataset supplies normalized trajectory observations. Trainer extracts `observations[:, 0, :]` only for the new conditional mode and forwards it as the BetaDiff loss label. A dedicated conditional training entry point creates a DiT with `attr_dim=53`; a dedicated evaluation config supplies reset observations to the existing sampler, which executes all 64 decoded actions without replanning.

**Tech Stack:** Python 3.12, PyTorch, DiT1d, BetaDiffLoss, RoboSuite, MuJoCo, unittest.

**Spec:** `docs/superpowers/specs/2026-09-21-conditional-open-loop-lift-contact-design.md`

## Global Constraints

- Keep the existing contact-augmented HDF5 data and its 9-D model action encoding unchanged.
- A condition is the existing normalized `observations[:, 0, :]`, with exact shape `[batch, 53]`; do not normalize it again.
- The conditional DiT uses `x_dim=62` and `attr_dim=53`; its checkpoint is incompatible with the current unconditional checkpoint.
- Inference conditions on the observation from `env.reset()` and executes all 64 generated actions open loop.
- Preserve unconditional Lift-contact training and evaluation behavior.
- Do not overwrite user-modified `configs/train_robomimic_lift_contact.json`, `train.sh`, or existing evaluation artifacts.

## Review Focus

- Contact batch with `contact_conditioning=False` must still return only the existing trajectory tensor; test this in Task 1.
- Condition must use time index zero rather than a random or final observation; test exact equality in Task 1.
- A non-53-D contact dataset must fail before model construction; test config validation in Task 2.
- Conditional evaluation must not silently fall back to `labels=None`; test config `use_labels=true` and the sampler input in Task 3.
- An evaluator with no checkpoint path must raise a direct configuration error rather than loading an unrelated unconditional snapshot; test CLI validation in Task 3.

---

### Task 1: Conditional contact batch interface in Trainer

**Files:**
- Modify: `training/trainer.py:30-145,267-342`
- Modify: `tests/test_contact_trainer.py`

**Interfaces:**
- Consumes: contact dataset batch keys `x` (`[B,64,62]`) and `observations` (`[B,64,53]`).
- Produces: `Trainer.next_contact_batch(with_condition: bool = False) -> Tensor | tuple[Tensor, Tensor]`.
- Produces: `Trainer(contact_conditioning: bool = False)` and loss labels equal to the first normalized observation when enabled.

- [ ] **Step 1: Write failing trainer tests**

```python
def test_conditional_contact_batch_uses_first_normalized_observation(self):
    trainer = Trainer.__new__(Trainer)
    trainer.dataset = ThreeExampleContactDataset()
    trainer.batch_size = trainer.batch_gpu = 2
    trainer.device = torch.device("cpu")
    trainer.dataloader = trainer._create_contact_dataloader()

    trajectories, condition = trainer.next_contact_batch(with_condition=True)

    self.assertEqual(trajectories.shape, (2, 64, 62))
    self.assertEqual(condition.shape, (2, 53))
    self.assertTrue(torch.equal(condition, trajectories[:, 0, :53]))


def test_unconditional_contact_batch_retains_tensor_return_type(self):
    trainer = Trainer.__new__(Trainer)
    trainer.dataset = ThreeExampleContactDataset()
    trainer.batch_size = trainer.batch_gpu = 2
    trainer.device = torch.device("cpu")
    trainer.dataloader = trainer._create_contact_dataloader()

    self.assertIsInstance(trainer.next_contact_batch(), torch.Tensor)
```

Update `ThreeExampleContactDataset.__getitem__` to return a 53-D `observations` tensor whose time-zero values match the first 53 channels of `x`.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python -m unittest tests.test_contact_trainer -v`

Expected: FAIL because `next_contact_batch()` has no `with_condition` parameter.

- [ ] **Step 3: Implement the conditional batch path**

Add `contact_conditioning=False` to `Trainer.__init__`, save `self.contact_conditioning`, and replace the batch helper with:

```python
def next_contact_batch(self, with_condition=False):
    try:
        batch = next(self.dataloader)
    except StopIteration:
        self.dataloader = self._create_contact_dataloader()
        batch = next(self.dataloader)
    trajectories = batch["x"].to(self.device)
    if not with_condition:
        return trajectories
    return trajectories, batch["observations"][:, 0, :].to(self.device)
```

In the `RoboMimicLiftContact` training branch, call it with `with_condition=self.contact_conditioning`; set `cond` to the returned 53-D tensor when true and `None` otherwise.

- [ ] **Step 4: Run focused trainer tests and verify GREEN**

Run: `python -m unittest tests.test_contact_trainer -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add training/trainer.py tests/test_contact_trainer.py
git commit -m "feat: condition lift contact batches on initial observation"
```

### Task 2: Conditional training entry point and configuration

**Files:**
- Create: `scripts/train_robomimic_lift_contact_cond.py`
- Create: `configs/train_robomimic_lift_contact_cond.json`
- Create: `tests/test_conditional_contact_training_config.py`

**Interfaces:**
- Consumes: `RoboMimicLiftDataset` with `observation_dim=53`, `action_dim=9`.
- Produces: `build_training_config(opts, dataset)` with `network_kwargs.attr_dim=53`.
- Produces: a trainer invocation with `task_name="RoboMimicLiftContact"` and `contact_conditioning=True`.

- [ ] **Step 1: Write failing config tests**

```python
def test_conditional_config_selects_initial_observation_conditioning(self):
    config = json.loads(Path("configs/train_robomimic_lift_contact_cond.json").read_text())
    self.assertEqual(config["Task"], "RoboMimicLiftContact")
    self.assertTrue(config["contact_conditioning"])
    self.assertEqual(config["outdir"], "train_robomimic_lift_contact_cond")
    self.assertEqual(config["data"], "../robomimic-dataset/lift/low_dim_v15_contact.hdf5")


def test_conditional_builder_requires_53_observation_and_9_action_dims(self):
    dataset = SimpleNamespace(observation_dim=52, action_dim=9)
    with self.assertRaisesRegex(ValueError, "53 observation"):
        module.build_training_config(SimpleNamespace(**VALID_OPTIONS), dataset)
```

Load the new script with `importlib.util.spec_from_file_location` so the test does not trigger `datasets.__init__`.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python -m unittest tests.test_conditional_contact_training_config -v`

Expected: FAIL because the conditional script and config do not exist.

- [ ] **Step 3: Add the dedicated training script and config**

Copy the safe direct dataset-module loading pattern from `scripts/train_robomimic_lift_contact.py`. In `build_training_config`, validate both dimensions and set:

```python
config.network_kwargs = dnnlib.EasyDict(
    x_dim=dataset.observation_dim + dataset.action_dim,
    attr_dim=dataset.observation_dim,
    d_model=384,
    n_heads=6,
    depth=12,
    dropout=0.1,
)
```

Pass `contact_conditioning=opts.contact_conditioning` to Trainer. The JSON must set `Task` to `RoboMimicLiftContact`, `contact_conditioning` to `true`, output directory to `train_robomimic_lift_contact_cond`, horizon to `64`, and use the existing contact HDF5 path. Retain the current loss and optimizer values in a new file; do not edit the user-modified unconditional config.

- [ ] **Step 4: Run focused tests and dry-run**

Run: `python -m unittest tests.test_conditional_contact_training_config -v && python scripts/train_robomimic_lift_contact_cond.py --config configs/train_robomimic_lift_contact_cond.json --dry-run`

Expected: PASS; printed network config has `x_dim: 62` and `attr_dim: 53`.

- [ ] **Step 5: Commit**

```bash
git add scripts/train_robomimic_lift_contact_cond.py configs/train_robomimic_lift_contact_cond.json tests/test_conditional_contact_training_config.py
git commit -m "feat: add conditional lift contact training entry point"
```

### Task 3: Conditional open-loop evaluator configuration

**Files:**
- Modify: `scripts/evaluate_robomimic_lift_contact.py:120-165`
- Create: `configs/evaluate_robomimic_lift_contact_cond.json`
- Create: `tests/test_conditional_contact_evaluation_config.py`

**Interfaces:**
- Consumes: an initial raw 53-D observation from `env.reset()` and the dataset state normalizer.
- Consumes: CLI `--network PATH` for the trained conditional checkpoint.
- Produces: `labels` with shape `[1,53]` on every rollout and full-horizon open-loop action execution.

- [ ] **Step 1: Write failing evaluator tests**

```python
def test_conditional_evaluation_config_enables_labels_and_has_no_checkpoint(self):
    config = json.loads(Path("configs/evaluate_robomimic_lift_contact_cond.json").read_text())
    self.assertTrue(config["use_labels"])
    self.assertEqual(config["task"], "RoboMimicLiftContact")
    self.assertEqual(config["network"], None)


def test_missing_network_path_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "--network"):
        module.resolve_network_path(SimpleNamespace(network=None), None)
```

- [ ] **Step 2: Run focused test and verify RED**

Run: `python -m unittest tests.test_conditional_contact_evaluation_config -v`

Expected: FAIL because the conditional evaluator config and `resolve_network_path` do not exist.

- [ ] **Step 3: Add explicit conditional checkpoint selection**

Add `--network` to the evaluator parser and this helper:

```python
def resolve_network_path(opts, network_override):
    network = network_override or getattr(opts, "network", None)
    if not network:
        raise ValueError("Conditional evaluation requires --network PATH")
    return network
```

Use the resolved path when loading the checkpoint. The conditional JSON sets `network` to `null`, `use_labels` to `true`, `task` to `RoboMimicLiftContact`, uses the contact HDF5, and writes to `robomimic_lift_contact_cond_results`. Do not modify evaluator control flow after `beta_sample`: it must execute the entire decoded action sequence.

- [ ] **Step 4: Run focused tests and conditional evaluation dry-run**

Run: `python -m unittest tests.test_conditional_contact_evaluation_config -v && python scripts/evaluate_robomimic_lift_contact.py --config configs/evaluate_robomimic_lift_contact_cond.json --dry-run`

Expected: tests PASS; dry-run validates the 53-D/9-D contact dataset without needing a checkpoint or RoboSuite rollout.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_robomimic_lift_contact.py configs/evaluate_robomimic_lift_contact_cond.json tests/test_conditional_contact_evaluation_config.py
git commit -m "feat: configure conditional open-loop lift evaluation"
```

### Task 4: Bounded CUDA validation and usage documentation

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: the Task 2 conditional entry point and Task 3 explicit checkpoint interface.
- Produces: runnable training and evaluation commands without changing unconditional commands.

- [ ] **Step 1: Add conditional usage documentation**

Add this exact training command to README:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact_cond.py --config configs/train_robomimic_lift_contact_cond.json
```

Add this exact evaluation command, replacing `<run-dir>` only after a conditional training run creates it:

```bash
python scripts/evaluate_robomimic_lift_contact.py --config configs/evaluate_robomimic_lift_contact_cond.json --network train_robomimic_lift_contact_cond/<run-dir>/network-snapshot-003000.pkl
```

State that this evaluator conditions once at reset and executes the 64-step sequence open loop.

- [ ] **Step 2: Run a one-trajectory conditional CUDA smoke test**

Create `/tmp/b2dp-lift-contact-cond-smoke.json` from the conditional config with `duration=0.00001`, `batch=1`, `tick=1`, `snap=1`, `dump=1`, and `outdir=/tmp/b2dp-lift-contact-cond-smoke`. Run:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact_cond.py --config /tmp/b2dp-lift-contact-cond-smoke.json
```

Expected: one optimization step finishes, TensorBoard event file exists, and `network-snapshot-000000.pkl` exists under the generated timestamped directory.

- [ ] **Step 3: Run final verification**

Run: `python -m unittest discover -s tests -v && python -m py_compile training/trainer.py scripts/train_robomimic_lift_contact_cond.py scripts/evaluate_robomimic_lift_contact.py && git diff --check`

Expected: all tests pass, all three modules compile, and no whitespace errors are reported.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: describe conditional lift contact workflow"
```
