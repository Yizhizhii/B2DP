#!/bin/bash
# Locate B2DP independently of the caller working directory
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root:$project_root/scripts${PYTHONPATH:+:$PYTHONPATH}"

# 运行训练脚本
# 选择训练类型，取消注释需要的训练命令

# B2DP扩散训练
# Hopper
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_Hopper_config.json

# Walker2D
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_Walker2D_config.json

# MountainCar
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_mountaincar.json 

# MetaPickPlace
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_meta_pick_place.json 

# RoboMimicLift
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_robomimic_lift.json 
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact.py --config configs/train_robomimic_lift_contact.json

# RoboMimicLift with two-finger contact labels and TensorBoard
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_robomimic_lift_contact.py --config configs/train_robomimic_lift_contact.json

# RoboMimicSquare
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_robomimic_square.json

# RoboMimicCan
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_robomimic_can.json

