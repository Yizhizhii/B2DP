"""针对Hopper任务的评估脚本"""

import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import dnnlib
from torch_utils import distributed as dist
from training.utils import Normalizer, Z_Normalizer
from environments.Walker2D.walker2d import Walker2dEnv
from datasets.walker2d_dataset import Walker2dDataset
from training.utils import open_loop
from training.projectors import SA_Projector
import time

# 从主评估脚本导入通用函数
from scripts.sampler import beta_sample, parse_int_list, StackedRandomGenerator, slow_randomize_segment

def evaluate_walker2d(opts, net, sampler_kwargs, seeds, batch_size=10):
    """评估函数"""
    # 加载数据集
    dataset = Walker2dDataset(
        data_path = opts.data,
        horizon = opts.horizon
    )
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    state_normalizer = dataset.state_normalizer
    action_normalizer = dataset.action_normalizer
    z_normalizer = dataset.state_z_normalizer
    # 条件配置
    condition = opts.use_labels
    if condition:
        attr_dim = dataset.attr_dim
        attr = dataset.attr_normalized
    else:
        attr_dim = None
        attr = None

    # 创建环境
    env = Walker2dEnv()

    # 准备日志文件
    log_path = os.path.join(opts.outdir, "log.txt")
    os.makedirs(opts.outdir, exist_ok=True)
    with open(log_path, 'w') as log_file:
        log_file.write("Epoch,MaxReward,MinReward,AvgReward,MaxSurvival,MinSurvival,AvgSurvival,ViolationRate(%),TotalTrajectories\n")

    # 迭代多个epoch进行评估
    epoch = 0
    while epoch < 10:
        best_reward = 0
        best_survives = 0
        violation_count = 0
        total_count = 0

        # 记录每次采样的指标
        epoch_rewards = []
        epoch_survivals = []

        # 重置环境
        start = env.reset()

        # 准备数据均值
        datamean = torch.tensor(opts.datamean)

        # 采样轨迹
        saved_count = 0
        all_v = []
        all_v2 = []
        sample_times = []  # 新增：记录每次采样时间
        while saved_count < 20:
            
            rnd = StackedRandomGenerator(torch.device('cuda'), seeds)
            # 准备潜变量：完全随机初始化
            latents1 = torch.rand(batch_size, opts.horizon, observation_dim + action_dim, device=torch.device('cuda'))
            # 准备潜变量：使用数据均值扩展
            latents2 = (datamean * sampler_kwargs['Scale'] + sampler_kwargs['Shift']).expand(batch_size, opts.horizon, observation_dim + action_dim).to(torch.device('cuda'))

            # 如果使用条件生成
            if condition:
                # 设置边界条件
                # s_range = torch.tensor([1.4800, 1.4800, 1.4970, 1.4970])
                # padding = torch.zeros(8)
                # bound_full = torch.cat([s_range, padding])
                # nor_c = state_normalizer.normalize(bound_full)
                
                # 设置起始状态, first z-score normalization, then limits normalize
                z_start = z_normalizer.normalize(torch.tensor(start))
                s0 = state_normalizer.normalize(torch.tensor(z_start))
                # s0 = torch.cat([s0, nor_c[:4]], dim=-1)
                
                # 构建条件输入
                conditions = torch.rand(batch_size, 16).to(torch.device('cuda'))
                conditions[:, :] = s0
            else:
                s0 = None
                conditions = None

            start_time = time.time()  # 记录采样开始时间
            # 使用Beta扩散采样器生成样本
            samples, samples1 = beta_sample(net, latents1, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
            end_time = time.time()  # 记录采样结束时间
            
            sample_times.append(end_time - start_time)  # 记录本次采样耗时
            
            # 使用Beta扩散采样器从数据均值生成样本
            samples2, samples3 = beta_sample(net, latents2, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
            
            # 保存原始采样结果
            sequence = samples.clone().cpu()
            sequence1 = samples1.clone().cpu()
            sequence2 = samples2.clone().cpu()

            # 对状态和动作进行反归一化
            un_s = z_normalizer.unnormalize(state_normalizer.unnormalize(sequence[:, :, :observation_dim]))
            un_a = action_normalizer.unnormalize(sequence[:, :, observation_dim:])
            #un_y = yB_normalizer.unnormalize(sequence[:, :, 1])
            #un_s[:, :, 1] = un_y

            un_s1 = z_normalizer.unnormalize(state_normalizer.unnormalize(sequence1[:, :, :observation_dim]))
            un_a1 = action_normalizer.unnormalize(sequence1[:, :, observation_dim:])
            #un_y1 = yB_normalizer.unnormalize(sequence1[:, :, 1])
            #un_s1[:, :, 1] = un_y1

            un_s2 = z_normalizer.unnormalize(state_normalizer.unnormalize(sequence2[:, :, :observation_dim]))
            un_a2 = action_normalizer.unnormalize(sequence2[:, :, observation_dim:])
            #un_y2 = yB_normalizer.unnormalize(sequence2[:, :, 1])
            #un_s2[:, :, 1] = un_y2

            # 检查是否超出边界
            dim1_values = un_s[:, :, 1]
            max_y = dim1_values.max(dim=1).values

            # upper_bound = s_range[2].item()
            # out_of_range = (max_y > upper_bound).sum().item()
            # violation_count += out_of_range
            # total_count += max_y.shape[0]

            # 准备轨迹和动作
            sampled_traj = un_s
            actions = un_a

            sampled_traj2 = un_s2
            actions2 = un_a2

            print(sampled_traj.shape, actions.shape)

            # 使用SA-projector投影轨迹
                        
            """ extra_name = "SA_proj_128_sigma_0.0021_0.2"
            proj = SA_Projector(env, sigma_min=0.0021, sigma_max=0.2, device='cuda')
            loaded = proj.load(extra=extra_name)
            if not loaded:  # 需要训练SA-projector
                trajs = dataset[:, :, :env.state_size]    # SA数据集中的状态序列
                actions = dataset[:, :, env.state_size:]  # SA数据集中的动作序列
                proj.train(Trajs=trajs, Actions=actions, extra=extra_name)

            s, a = proj.project_traj(Trajs=sampled_traj, sigma=0.0, Actions=actions)
            s2, a2 = proj.project_traj(Trajs=sampled_traj2, sigma=0.2, Actions=actions2)
            sampled_traj = s
            actions = a
            sampled_traj2 = s2
            actions2 = a2  """
            

            # 创建保存目录
            od = os.path.join(opts.outdir, f"epoch-{epoch}")
            os.makedirs(od, exist_ok=True)
            save_path = os.path.join(od, f"traj_{saved_count+1:03d}.png")

            # 创建新的图形
            plt.figure(figsize=(10, 8))

            # 使用开环控制器评估轨迹
            # actions shape: [10, 300, 6]
            rewards = []
            survivals = []
            for i in range(actions.shape[0]):
                reward, survival, open_loop_traj = open_loop(env, start, actions[i])
                rewards.append(reward)
                survivals.append(survival)
            # 选取reward和survival最高的那一条
            max_idx = int(np.argmax(survivals))
            reward = rewards[max_idx]
            survival = survivals[max_idx]

            rewards2 = []
            survivals2 = []
            for i in range(actions2.shape[0]):
                reward2, survival2, open_loop_traj2 = open_loop(env, start, actions2[i])
                rewards2.append(reward2)
                survivals2.append(survival2)
            max_idx2 = int(np.argmax(survivals2))
            reward2 = rewards2[max_idx2]
            survival2 = survivals2[max_idx2]

            print(f"Walker2d获得奖励: {reward:.2f}，存活率: {survival*100:.0f}% | "
                f"{reward2:.2f}，存活率: {survival2*100:.0f}%")

            # 选择最好的结果
            if reward2 > reward:
                reward = reward2
                survival = survival2

            # 记录指标
            epoch_rewards.append(reward)
            epoch_survivals.append(survival)

            # 更新最佳指标
            if survival >= best_survives:
                best_survives = survival
            if reward >= best_reward:
                best_reward = reward

            # 释放资源
            plt.close()
            saved_count += 1

        # 绘制轨迹曲线图
        plt.figure(figsize=(12, 6))

        # 第一组curves用黑色绘制
        for v in all_v:
            plt.plot(v, color='black', linewidth=1.5)

        # 第二组curves用米色绘制
        for v2 in all_v2:
            plt.plot(v2, color='#eedcb1', linewidth=1.5)

        # 固定纵坐标范围
        plt.ylim(0, 1)

        # 添加标签和标题
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.title("Actual V — two sets (black vs #eedcb1)")

        # 关闭网格
        plt.grid(False)

        plt.tight_layout()
        plt.savefig(os.path.join(opts.outdir, f'trajectory_curves_epoch{epoch}.png'))
        plt.close()

        # 计算采样时间统计
        if sample_times:
            max_time = max(sample_times)
            min_time = min(sample_times)
            avg_time = sum(sample_times) / len(sample_times)
            print(f"⏱️ 采样时间 — 最大: {max_time:.4f}s, 最小: {min_time:.4f}s, 平均: {avg_time:.4f}s")

        # 计算统计指标
        violation_rate = violation_count / total_count if total_count > 0 else 0.0
        max_reward = max(epoch_rewards) if epoch_rewards else 0
        min_reward = min(epoch_rewards) if epoch_rewards else 0
        avg_reward = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
        max_surv = max(epoch_survivals) if epoch_survivals else 0
        min_surv = min(epoch_survivals) if epoch_survivals else 0
        avg_surv = sum(epoch_survivals) / len(epoch_survivals) if epoch_survivals else 0

        epoch += 1
        print(f"✅ 第{epoch}个Epoch完成。")
        print(f"   奖励   — 最大: {max_reward:.2f}, 最小: {min_reward:.2f}, 平均: {avg_reward:.2f}")
        print(f"   存活率 — 最大: {max_surv*100:.1f}%, 最小: {min_surv*100:.1f}%, 平均: {avg_surv*100:.1f}%")
        print(f"🚨 违规率 (max_y > upper_bound): {violation_rate * 100:.2f}% 在 {total_count} 条轨迹中")

        # 将统计指标写入日志
        with open(log_path, 'a') as log_file:
            log_file.write(
                f"{epoch},"
                f"{max_reward:.2f},{min_reward:.2f},{avg_reward:.2f},"
                f"{max_surv*100:.1f},{min_surv*100:.1f},{avg_surv*100:.1f},"
                f"{violation_rate*100:.2f},{total_count}\n"
            )

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估Walker2d任务的扩散生成模型')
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
    evaluate_walker2d(opts, net, sampler_kwargs, seeds) 