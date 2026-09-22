# RoboMimic Lift Contact Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train B2DP on the contact-augmented RoboMimic Lift dataset and monitor every optimizer step with TensorBoard.

**Architecture:** Extend the Lift dataset encoder to represent raw eight-dimensional actions as nine model dimensions: six normalized continuous controls, a two-class one-hot gripper command, and an unchanged binary contact label. Add a contact-specific Trainer data branch and a rank-zero TensorBoard logger, then expose both through a dedicated script and config.

**Tech Stack:** Python 3.12, PyTorch, HDF5/h5py, B2DP DiT and BetaDiffLoss, torch.utils.tensorboard, unittest.

**Spec:** `docs/superpowers/specs/2026-09-20-robomimic-lift-contact-training-design.md`

## Global Constraints

- The input dataset is `/root/autodl-tmp/robomimic-dataset/lift/low_dim_v15_contact.hdf5`; never modify it.
- Raw actions are six continuous controls, one `-1/1` gripper command, and one `0/1` contact value.
- Contact model action dimension is exactly 9: 6 normalized continuous, 2 one-hot gripper, and 1 binary contact.
- Preserve legacy seven-dimensional Lift encoding and behavior.
- Only distributed rank zero creates TensorBoard event files.
- Preserve user-provided `training/trainer.py` behavior outside the new contact branch.

## Review Focus

- Legacy `(T, 7)` actions retain their six-continuous-plus-gripper encoding.
- Invalid contact values fail before training starts.
- An exhausted contact DataLoader restarts instead of ending training after one epoch.
- Nonzero ranks do not create event files.
- TensorBoard loss is the mean before loss scaling.

---

### Task 1: Contact action encoding

**Files:**
- Modify: `datasets/robomimic_lift_dataset.py`
- Modify: `tests/test_robomimic_lift_contact.py`

**Interfaces:**
- Consumes HDF5 action arrays of shape `(T, 7)` or `(T, 8)`.
- Produces `actions_normalized` with 9 final dimensions for raw 8D actions.

- [ ] **Step 1: Write failing tests**

```python
def test_contact_actions_keep_contact_and_encode_gripper():
    dataset = RoboMimicLiftDataset(CONTACT_DATASET_PATH)
    encoded = dataset.actions_normalized.numpy()
    assert encoded.shape[-1] == 9
    assert np.array_equal(encoded[..., 6:8].argmax(-1) * 2 - 1, dataset.actions[..., 6])
    assert np.array_equal(encoded[..., 8], dataset.actions[..., 7])

def test_contact_actions_must_be_binary(tmp_path):
    path = write_lift_fixture(tmp_path, action=[0, 0, 0, 0, 0, 0, -1, 0.5])
    with self.assertRaisesRegex(ValueError, "contact_info"):
        RoboMimicLiftDataset(path)
```

- [ ] **Step 2: Run the test**

Run: `python -m unittest tests.test_robomimic_lift_contact -v`

Expected: FAIL because the loader currently treats the final raw column as gripper.

- [ ] **Step 3: Implement schema-aware encoding**

In `_create_normalizers`, branch on raw action dimension. For 8D data fit `action_normalizer` to `actions[..., :6]`; require `actions[..., 7]` to be 0 or 1; encode `actions[..., 6]` with `one_hot(((gripper + 1) / 2).long(), num_classes=2)`; concatenate normalized continuous controls, gripper one-hot, and contact column. Retain the existing 7D branch unchanged.

- [ ] **Step 4: Verify green**

Run: `python -m unittest tests.test_robomimic_lift_contact -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add datasets/robomimic_lift_dataset.py tests/test_robomimic_lift_contact.py
git commit -m "feat: encode robomimic lift contact actions"
```

### Task 2: TensorBoard metric helper

**Files:**
- Create: `training/contact_logging.py`
- Create: `tests/test_contact_logging.py`

**Interfaces:**
- Produces `ContactTrainingLogger(run_dir, enabled, rank, writer_factory=SummaryWriter)`.
- Produces `log(step, loss, lr, grad_norm, contact_ratio)` and `close()`.

- [ ] **Step 1: Write failing tests**

```python
def test_rank_zero_writes_expected_scalars(tmp_path):
    writer = RecordingWriter()
    logger = ContactTrainingLogger(tmp_path, True, 0, writer_factory=lambda _: writer)
    logger.log(12, 0.25, 1e-4, 3.0, 0.16)
    assert writer.scalars == [
        ("train/loss", 0.25, 12), ("train/lr", 1e-4, 12),
        ("train/grad_norm", 3.0, 12), ("data/contact_ratio", 0.16, 12),
    ]

def test_nonzero_rank_has_no_writer(tmp_path):
    assert ContactTrainingLogger(tmp_path, True, 1, fail_if_called).writer is None
```

- [ ] **Step 2: Run the test**

Run: `python -m unittest tests.test_contact_logging -v`

Expected: FAIL because `training.contact_logging` does not exist.

- [ ] **Step 3: Implement logger**

Create the writer only when `enabled and rank == 0`, with event directory `Path(run_dir) / "tensorboard"`. Implement `log` using four `add_scalar` calls with the tag names from Step 1. Implement `close` as a no-op without a writer and as `writer.close()` otherwise.

- [ ] **Step 4: Verify green**

Run: `python -m unittest tests.test_contact_logging -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add training/contact_logging.py tests/test_contact_logging.py
git commit -m "feat: add tensorboard contact training logger"
```

### Task 3: Contact data branch in Trainer

**Files:**
- Modify: `training/trainer.py`
- Create: `tests/test_contact_trainer.py`

**Interfaces:**
- Consumes `task_name="RoboMimicLiftContact"`, a dataset that returns `x` and `actions`, and `tensorboard=True`.
- Produces GPU trajectory batches with final dimension 62 (53 observation + 9 action).
- Produces TensorBoard metrics after each optimizer update.

- [ ] **Step 1: Write failing tests**

```python
def test_contact_batch_restarts_after_iterator_exhaustion():
    trainer = trainer_without_cuda(contact_dataset_with_two_examples())
    first = trainer.next_contact_batch()
    second = trainer.next_contact_batch()
    third = trainer.next_contact_batch()
    assert first.shape[-1] == 62
    assert torch.equal(first, third)
```

- [ ] **Step 2: Run the test**

Run: `python -m unittest tests.test_contact_trainer -v`

Expected: FAIL because `Trainer` has no contact setup or `next_contact_batch`.

- [ ] **Step 3: Implement contact setup and metrics**

In `Trainer.__init__`, add a `RoboMimicLiftContact` branch that stores dataset dimensions, sets `total_trajs=len(dataset)`, and creates a shuffled pinned-memory DataLoader. Add `next_contact_batch` that retrieves `batch["x"]`, recreates its iterator on `StopIteration`, and moves the result to device. Construct `ContactTrainingLogger(self.run_dir, tensorboard, dist.get_rank())`. In `train`, select the contact batch and `cond=None`; retain the unscaled batch loss mean before scaling/backpropagation; compute gradient global L2 norm immediately before `optimizer.step()`; log that loss, current LR, gradient norm, and `trajectories[..., -1].mean()` immediately after the optimizer step. Call logger close in the enclosing `finally` block.

- [ ] **Step 4: Verify green**

Run: `python -m unittest tests.test_contact_trainer -v`

Expected: PASS without initializing CUDA by testing the extracted batch helper and logger injection points.

- [ ] **Step 5: Commit**

```bash
git add training/trainer.py tests/test_contact_trainer.py
git commit -m "feat: train contact augmented lift trajectories"
```

### Task 4: Contact training entry point and config

**Files:**
- Create: `scripts/train_robomimic_lift_contact.py`
- Create: `configs/train_robomimic_lift_contact.json`
- Modify: `train.sh`
- Modify: `tests/test_robomimic_lift_contact.py`

**Interfaces:**
- Consumes `--config configs/train_robomimic_lift_contact.json`.
- Produces timestamped directories under `train_robomimic_lift_contact/`, including `tensorboard/`.

- [ ] **Step 1: Write failing config test**

```python
def test_contact_training_config_selects_dataset_and_tensorboard():
    config = json.loads(Path("configs/train_robomimic_lift_contact.json").read_text())
    assert config["Task"] == "RoboMimicLiftContact"
    assert config["data"] == "../robomimic-dataset/lift/low_dim_v15_contact.hdf5"
    assert config["tensorboard"] is True
```

- [ ] **Step 2: Run the test**

Run: `python -m unittest tests.test_robomimic_lift_contact -v`

Expected: FAIL because the config does not exist.

- [ ] **Step 3: Implement entry point**

Create a focused script that loads JSON, initializes distributed mode, constructs `RoboMimicLiftDataset`, requires `dataset.action_dim == 9`, configures `x_dim=dataset.observation_dim + dataset.action_dim`, constructs the same beta-diffusion loss settings as `scripts/train.py`, and constructs `Trainer(task_name="RoboMimicLiftContact", dataset=dataset, horizon=opts.H, condition=False, run_dir=opts.outdir, tensorboard=True, **c)`. Add the corresponding commented launch command to `train.sh`.

- [ ] **Step 4: Verify config and syntax**

Run: `python -m unittest discover -s tests -v && python -m py_compile scripts/train_robomimic_lift_contact.py && python -m json.tool configs/train_robomimic_lift_contact.json >/dev/null`

Expected: all tests pass, the script compiles, and JSON parses.

- [ ] **Step 5: Commit**

```bash
git add scripts/train_robomimic_lift_contact.py configs/train_robomimic_lift_contact.json train.sh tests/test_robomimic_lift_contact.py
git commit -m "feat: add robomimic lift contact training entry point"
```

### Task 5: GPU smoke test and documentation

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes the finished contact config on a CUDA-capable host.
- Produces an event file beneath `train_robomimic_lift_contact/training_*/tensorboard/`.

- [ ] **Step 1: Run one bounded launch**

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/train_robomimic_lift_contact.py \
  --config configs/train_robomimic_lift_contact.json
```

- [ ] **Step 2: Verify event output**

Run: `find train_robomimic_lift_contact -path '*/tensorboard/events.out.tfevents.*' -type f -print`

Expected: an event file and a network snapshot in the same timestamped run directory.

- [ ] **Step 3: Document commands**

Add these exact commands to README:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact.py --config configs/train_robomimic_lift_contact.json
tensorboard --logdir train_robomimic_lift_contact
```

- [ ] **Step 4: Final verification**

Run: `python -m unittest discover -s tests -v && git diff --check`

Expected: PASS and no whitespace errors.

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: describe contact training monitoring"
```

