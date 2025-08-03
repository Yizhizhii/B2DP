#!/bin/bash
# 设置PYTHONPATH，确保Python能找到项目模块
export PYTHONPATH=$PYTHONPATH:$(pwd)

# 运行训练脚本
# 选择训练类型，取消注释需要的训练命令

# B2DP扩散训练
# Hopper
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_Hopper_config.json

# Walker2D
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_Walker2D_config.json

# MountainCar
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_mountaincar.json 

# MetaPickPlace
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_meta_pick_place.json 

# RoboMimicLift
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_robomimic_lift.json 

# RoboMimicSquare
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_robomimic_square.json

# RoboMimicCan
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train.py --config configs/train_robomimic_can.json

