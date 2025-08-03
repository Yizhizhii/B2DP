# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""针对Maze2d任务的评估脚本"""

import os
import io
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import contextlib
import tqdm
import dnnlib
from torch_utils import distributed as dist
from datasets import GoalDataset
from training.rendering import Maze2dRenderer
import datasets as datasets

# 从工具模块导入通用函数
from evaluate_utils import (
    beta_sample, parse_int_list, sbd_sampler,
    StackedRandomGenerator
)

def evaluate_maze2d(opts, net, sampler_kwargs, seeds, rank_batches, batch_size=1):
    """Maze2d任务评估函数"""
    
    # 构造数据集
    dataset = GoalDataset(
        env=opts.env,
        horizon=opts.horizon,
        normalizer=opts.normalizer,
        preprocess_fns=opts.preprocess_fns,
        use_padding=opts.use_padding,
        max_path_length=opts.max_path_length,
    )
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    normalizer = dataset.normalizer

    # 选择采样器类型
    sampler_type = opts.get('sampler', 'beta')
    
    # 针对每个 batch_seeds 循环，记录日志并生成对应图片
    for iter_idx, batch_seeds in enumerate(tqdm.tqdm(rank_batches, unit='batch', disable=(dist.get_rank() != 0))):
        # 如果当前 batch 没有 seed 则跳过
        if len(batch_seeds) == 0:
            continue

        # 使用 StringIO 收集本次循环的所有 print 输出
        log_buffer = io.StringIO()
        with contextlib.redirect_stdout(log_buffer):
            torch.distributed.barrier()

            # 加载环境和渲染器
            env = datasets.load_environment(opts.env)
            renderer = Maze2dRenderer(env=opts.env)

            # 重置起点：每次迭代都重新初始化
            s0 = env.reset()
            print(f'起点: {s0}')
            nor_s0 = torch.tensor(dataset.normalizer.normalize(s0, 'observations'))

            # 重置终点：设置新的目标点
            env.set_target()
            target_xy = env._target
            print(f'终点: {target_xy}')
            target = np.array([*target_xy, 0., 0.])
            nor_target = torch.tensor(dataset.normalizer.normalize(target, 'observations'))

            # 准备数据均值
            datamean = torch.tensor(opts.datamean)
            print(f'datamean: {datamean}')

            # 创建随机生成器
            rnd = StackedRandomGenerator(torch.device('cuda'), batch_seeds)

            # 准备潜变量
            latents = (datamean * sampler_kwargs['Scale'] + sampler_kwargs['Shift']).expand(batch_size, opts.horizon, observation_dim + action_dim).to(torch.device('cuda'))
            print(f'latents.shape: {latents.shape}')

            # 重置采样起止位置
            latents[:, 0, :observation_dim] = nor_s0  # 起点
            latents[:, -1, :observation_dim] = nor_target  # 终点

            # 构造条件输入（将起点和终点都作为条件输入）
            conditions = torch.rand(batch_size, observation_dim * 2).to(torch.device('cuda'))  # 初始和终点都作为cond输入
            conditions[:, :] = torch.cat((nor_s0, nor_target), dim=-1)  # 初始位置作为attr输入
            print(f'条件形状: {conditions.shape}')

            # 根据采样器类型选择采样器
            if sampler_type == 'dirichlet':
                # 使用Dirichlet采样器
                dist.print0('使用Dirichlet采样器生成样本')
                samples, samples1 = sbd_sampler(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
            else:
                # 使用Beta采样器（默认）
                dist.print0('使用Beta采样器生成样本')
                # 确认采样器参数
                have_ablation_kwargs = any(x in sampler_kwargs for x in ['solver', 'discretization', 'schedule', 'scaling'])
                print(f'具有高级参数? {have_ablation_kwargs}')
                samples, samples1 = beta_sample(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)

            # 保存采样结果
            sequence = samples.cpu()
            un_s = dataset.normalizer.unnormalize(sequence[:, :, :observation_dim], 'observations')
            un_a = dataset.normalizer.unnormalize(sequence[:, :, observation_dim:], 'actions')
            x_un = torch.cat((un_s, un_a), dim=-1)

            # 执行轨迹仿真
            rollout = [s0.copy()]
            total_reward = 0
            for t in range(env.max_episode_steps):
                state = env.state_vector().copy()

                if t == 0:
                    samples = x_un
                    actions = un_a[0]
                    seq = un_s[0]

                # 选择下一个路径点
                if t < len(seq) - 1:
                    next_waypoint = seq[t+1]
                else:
                    next_waypoint = seq[-1]
                    next_waypoint[2:] = 0

                # 简单控制器：根据状态差计算动作
                action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])
                next_observation, reward, terminal, _ = env.step(action)
                total_reward += reward
                score = env.get_normalized_score(total_reward)
                print(f't: {t} | r: {reward:.2f} |  累计: {total_reward:.2f} | 得分: {score:.4f} | {action}')
                xy = next_observation[:2]
                goal = env.unwrapped._target
                print(f'迷宫 | 位置: {xy} | 目标: {goal}')

                rollout.append(next_observation.copy())
                if terminal:
                    break

            print(f'采样动作最大值: {x_un[:, :, observation_dim:].max()}')
            print(f'采样动作最小值: {x_un[:, :, observation_dim:].min()}')

            # 保存 rollout 图片，文件名包含 rank 和当前迭代号
            rollout_filename = os.path.join(opts.outdir, f"rollout_rank{dist.get_rank()}_iter{iter_idx}.png")
            renderer.composite(rollout_filename, np.array(rollout)[None], ncol=1)

            # 绘制并保存动作分布的直方图
            data = x_un[:, :, observation_dim:].cpu().numpy().flatten()
            plt.figure(figsize=(8, 6))
            plt.hist(data, bins=50, density=True, alpha=0.75, color='skyblue', edgecolor='black')
            plt.xlabel('值')
            plt.ylabel('密度')
            plt.title('动作值分布')
            plt.grid(True)
            hist_filename = os.path.join(opts.outdir, f"samples_action_distribution_rank{dist.get_rank()}_iter{iter_idx}.png")
            plt.savefig(hist_filename, dpi=300)
            plt.close()

        # 将本次迭代的 log 内容写入对应的 log 文件
        log_filename = os.path.join(opts.outdir, f"log_rank{dist.get_rank()}_iter{iter_idx}.txt")
        with open(log_filename, "w") as log_file:
            log_file.write(log_buffer.getvalue())

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估Maze2d任务的扩散生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        opts = dnnlib.EasyDict(json.load(f))
    
    # 初始化分布式环境
    dist.init()
    
    # 解析种子
    seeds = parse_int_list(opts.seeds)
    num_batches = ((len(seeds) - 1) // (opts.max_batch_size * dist.get_world_size()) + 1) * dist.get_world_size()
    all_batches = torch.as_tensor(seeds).tensor_split(num_batches)
    rank_batches = all_batches[dist.get_rank() :: dist.get_world_size()]
    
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
    evaluate_maze2d(opts, net, sampler_kwargs, seeds, rank_batches) 