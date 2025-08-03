# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""针对Quadcopter任务的评估脚本"""

import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import dnnlib
from torch_utils import distributed as dist
from training.utils import Normalizer
from Quadcopter.quadcopter import QuadcopterEnv
from datasets.quadcopter_dataset import QuadcopterDataset
from training.utils import open_loop

# 从工具模块导入通用函数
from evaluate_utils import (
    beta_sample, parse_int_list, 
    StackedRandomGenerator, slow_randomize_segment
)

def evaluate_quadcopter(opts, net, sampler_kwargs, seeds, batch_size=1):
    """Quadcopter任务评估函数"""
    
    # 加载数据集
    dataset = QuadcopterDataset(
        data_path=opts.get("data", "/root/autodl-tmp/DDAT/code/Quadcopter/datasets/Quadcopter_1000trajs_200steps.npz")
    )
    pos_dim = dataset.pos_dim
    quat_dim = dataset.quat_dim
    act_dim = dataset.action_dim

    # 获取各种归一化器
    cond_normalizer = dataset.cond_normalizer
    pos_normalizer = dataset.pos_normalizer
    quat_normalizer = dataset.quat_normalizer
    vel_normalizer = dataset.vel_normalizer
    ang_vel_normalizer = dataset.ang_vel_normalizer
    rotor_vel_normalizer = dataset.rotor_vel_normalizer
    action_normalizer = dataset.action_normalizer

    # 加载Quadcopter环境
    env = QuadcopterEnv()
    start = env.reset()

    # 准备初始状态
    s0 = torch.tensor(start, device=torch.device('cuda'))
    
    # 设置目标区域范围 (可根据需要调整)
    s_range = torch.tensor([-1.6, -1.6, 0.66, 0.66], device=torch.device('cuda'))

    # 归一化初始状态
    nor_s0 = torch.zeros(17)
    nor_s0[:3] = pos_normalizer.normalize(s0[:3].cpu())
    nor_s0[3:7] = quat_normalizer.normalize(s0[3:7].cpu())
    nor_s0[7:10] = vel_normalizer.normalize(s0[7:10].cpu())
    nor_s0[10:13] = ang_vel_normalizer.normalize(s0[10:13].cpu())
    nor_s0[13:17] = rotor_vel_normalizer.normalize(s0[13:17].cpu())

    # 归一化条件
    nor_cond = cond_normalizer.normalize(s_range.cpu())
    nor_s0 = torch.cat([nor_s0, nor_cond], dim=-1)

    # 准备数据均值
    datamean = torch.tensor(opts.datamean)
    print(f"datamean: {datamean}")

    # 创建随机生成器
    rnd = StackedRandomGenerator(torch.device('cuda'), seeds)

    # 准备潜变量
    latents = (datamean * sampler_kwargs['Scale'] + sampler_kwargs['Shift']).expand(batch_size, 200, act_dim).to(torch.device('cuda'))

    # 准备条件（可以为None）
    conditions = None

    # 创建保存目录
    save_dir = opts.get("outdir", "output/quadcopter_traj/")
    os.makedirs(save_dir, exist_ok=True)
    
    # 循环采样直到保存25张图片
    saved_count = 0
    while saved_count < 25:
        # 使用Beta扩散采样器生成样本
        samples, samples1 = beta_sample(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)

        # 保存采样结果
        sequence = samples.clone()
        
        # 对动作进行反归一化
        un_act = action_normalizer.unnormalize(sequence[:, :, :].cpu())

        # 准备轨迹和动作
        sampled_traj = dataset.original_states
        actions = sequence

        # 使用开环控制器评估轨迹
        reward, survival, open_loop_traj = open_loop(env, start, actions[0])
        print(f"Quadcopter获得奖励: {reward:.2f}，存活率: {survival*100:.0f}%")
        
        # 保存轨迹图像
        save_path = os.path.join(save_dir, f"traj_{saved_count+1:03d}")
        os.makedirs(save_path, exist_ok=True)
        
        # 创建新的图形
        plt.figure(figsize=(10, 8))
        
        # 绘制轨迹比较
        env.traj_comparison(sampled_traj[0], "sampled", open_loop_traj, "open-loop", 
                          title=f"quadcopter_traj_{saved_count+1}", save_path=save_path)
        
        # 关闭图形以释放内存
        plt.close()
        
        saved_count += 1
        print(f"已保存轨迹 {saved_count}/25")

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估Quadcopter任务的扩散生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        opts = dnnlib.EasyDict(json.load(f))
    
    # 初始化分布式环境
    dist.init()
    
    # 解析种子
    seeds = parse_int_list(opts.seeds)
    
    # 加载网络
    dist.print0(f'从"{opts.network}"加载网络...')
    with dnnlib.util.open_url(opts.network, verbose=(dist.get_rank() == 0)) as f:
        net = pickle.load(f)['ema'].to(torch.device('cuda'))
    
    # 准备采样器参数
    sampler_kwargs = {
        'num_steps': opts.num_steps,
        'eta': opts['loss_kwargs']['eta'],
        'Scale': opts['loss_kwargs']['Scale'],
        'Shift': opts['loss_kwargs']['Shift'],
        'sigmoid_start': opts['loss_kwargs']['sigmoid_start'],
        'sigmoid_end': opts['loss_kwargs']['sigmoid_end'],
        'sigmoid_power': opts['loss_kwargs']['sigmoid_power']
    }
    
    # 运行评估
    evaluate_quadcopter(opts, net, sampler_kwargs, seeds) 