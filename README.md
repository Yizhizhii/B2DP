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
