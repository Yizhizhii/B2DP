# B2DP

## RoboMimic Lift contact training

The contact-augmented Lift dataset stores six continuous actions, a one-dimensional
gripper command encoded as two model channels, and a final binary contact channel.
Launch training with:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact.py --config configs/train_robomimic_lift_contact.json
```

Monitor the rank-zero training scalars (`train/loss`, `train/lr`,
`train/grad_norm`, and `data/contact_ratio`) with:

```bash
tensorboard --logdir train_robomimic_lift_contact
```

## Conditional open-loop Lift contact training

Train a separate conditional model that receives the normalized 53-D initial observation:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact_cond.py --config configs/train_robomimic_lift_contact_cond.json
```

After training, evaluate it with its own checkpoint (the conditional checkpoint is not compatible with the unconditional model):

```bash
python scripts/evaluate_robomimic_lift_contact.py --config configs/evaluate_robomimic_lift_contact_cond.json --network train_robomimic_lift_contact_cond/<run-dir>/network-snapshot-003000.pkl
```

The evaluator conditions once from `env.reset()` and then executes the generated 64-step action sequence open loop.
