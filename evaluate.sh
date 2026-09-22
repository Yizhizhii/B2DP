#!/bin/bash
# Locate B2DP independently of the caller working directory
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root:$project_root/scripts${PYTHONPATH:+:$PYTHONPATH}"

# 选择评估模式和任务：

# 1. 使用主评估脚本 (按配置文件中的task选择)
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/evaluate_main.py --config configs/evaluate_config.json

# 2. 使用主评估脚本 (在命令行指定任务)
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/evaluate_main.py --config configs/evaluate_config.json --task Hopper

# 3. 直接运行特定任务评估脚本
# Hopper 评估
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/evaluate_hopper.py --config configs/evaluate_hopper.json

# Walker2d 评估
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/evaluate_tasks/evaluate_walker2d.py --config configs/evaluate_walker2d.json

# MountainCar 评估
# python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/evaluate_mountaincar.py --config configs/evaluate_mountaincar.json --sample_first_action

# RoboMimicLift 评估
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/evaluate_tasks/evaluate_robomimic_lift.py --config configs/evaluate_robomimic.json