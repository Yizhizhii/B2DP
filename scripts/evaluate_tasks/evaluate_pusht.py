# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""针对PushT任务的评估脚本"""

import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
from datetime import datetime
from PIL import Image
import dnnlib
import gymnasium as gym
import gym_pusht
from torch_utils import distributed as dist
from training.utils import Normalizer
from datasets.pusht_dataset import PushTDataset

# 从工具模块导入通用函数
from evaluate_utils import (
    beta_sample, parse_int_list, 
    StackedRandomGenerator
)

def evaluate_pusht(opts, net, sampler_kwargs, seeds, batch_size=1, num_trajectories=5):
    """PushT任务评估函数"""
    
    # 加载数据集
    dataset = PushTDataset(
        data_path=opts.get("data", "/root/autodl-tmp/BetaDiffuser/datasets/datasets/data_pushT/pusht/pusht_cchi_v7_replay.zarr")
    )
    
    # 获取数据维度
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim

    # 一次性加载所有轨迹
    all_trajectories = []
    all_conditions = []
    
    # 遍历数据集加载所有轨迹
    for i in range(len(dataset)):
        data = dataset[i]
        # 将观察和动作连接起来
        traj = torch.cat([data['observations'], data['actions']], dim=-1)
        all_trajectories.append(traj)
        all_conditions.append(data['conditions'])
    
    # 转换为tensor并移到设备上
    x = torch.stack(all_trajectories).to(torch.device('cuda'))
    attr = torch.stack(all_conditions).to(torch.device('cuda'))

    # 创建归一化器
    obs_normalizer = Normalizer(x)           
    attr_normalizer = Normalizer(attr)  
    
    # 加载PushT环境
    env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
    start, info = env.reset()

    # 准备初始状态
    s0 = np.concatenate((start, start[:2]))
    print(f"初始状态: {s0}")

    s0 = torch.tensor(s0, device=torch.device('cuda'))
    nor_s0 = attr_normalizer.normalize(s0)

    # 准备数据均值
    datamean = torch.tensor(opts.datamean)

    trajectories = []
    frames = []

    # 生成多条轨迹
    for i in range(num_trajectories):
        rnd = StackedRandomGenerator(torch.device('cuda'), seeds)

        # 准备潜变量，使用数据均值扩展
        latents = (datamean * sampler_kwargs['Scale'] + sampler_kwargs['Shift']).expand(batch_size, 246, observation_dim + action_dim).to(torch.device('cuda'))
        
        # 设置起点
        latents[:, 0, :observation_dim+action_dim] = nor_s0
        
        # 设置条件
        conditions = torch.rand(batch_size, observation_dim+action_dim).to(torch.device('cuda'))
        conditions[:, :] = nor_s0

        # 使用Beta扩散采样器生成样本
        samples, samples1 = beta_sample(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)

        # 保存采样结果
        sequence = samples.clone()
        x_un = obs_normalizer.unnormalize(sequence)
        x_un[:, 0, :] = s0

        # 提取动作序列
        actions = x_un[0, :16, observation_dim:].cpu()
        trajectories.append(actions)
        
        # 在环境中执行轨迹
        env.reset()  # 重置环境
        for k in range(len(actions)):
            action = actions[k].numpy()  # 转换为numpy数组
            observation, reward, terminated, truncated, info = env.step(action)
            print(f"第{k}步 - 观察值: {observation[:2]}")
            
            # 获取当前帧
            frame = env.render()
            # 将numpy数组转换为PIL图像
            img = Image.fromarray(frame)
            frames.append(img)

            # 更新下一步的初始状态
            tmp_s0 = np.concatenate((observation, observation[:2]))
            s0 = torch.tensor(tmp_s0, device=torch.device('cuda'))
            nor_s0 = attr_normalizer.normalize(s0)

    # 保存轨迹为GIF
    trajectories = torch.stack(trajectories)
    print(f"轨迹形状: {trajectories.shape}")
    save_dir = opts.get("outdir", 'output/gifs')
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gif_path = os.path.join(save_dir, f'trajectory_{timestamp}.gif')
    
    # 保存GIF动画
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,  # 每帧显示时间(ms)
        loop=0  # 无限循环
    )
    print(f"轨迹已保存为: {gif_path}")
    env.close()

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估PushT任务的扩散生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--num_trajectories', type=int, default=5, help='要生成的轨迹数量')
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
    evaluate_pusht(opts, net, sampler_kwargs, seeds, num_trajectories=args.num_trajectories) 