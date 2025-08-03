
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import dnnlib
from torch_utils import distributed as dist
from training.utils import Normalizer
from datasets.meta_pick_place_dataset import MetaPickPlaceDataset

# 从工具模块导入通用函数
from sampler import (
    beta_sample, parse_int_list, 
    StackedRandomGenerator
)

def evaluate_meta_pick_place(opts, net, sampler_kwargs, seeds, batch_size=1, num_episodes=10):
    """Meta-Pick-Place任务评估函数"""
    
    # 加载数据集
    dataset = MetaPickPlaceDataset(
        data_path=opts.get("data", "/root/autodl-tmp/BetaDiffuser/environments/meta-pick-place/datasets/test-00000-of-00001-c97321911f4d1600.parquet")
    )
    
    # 获取数据维度
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    horizon = dataset.horizon
    
    # 获取归一化器
    state_normalizer = dataset.state_normalizer
    action_normalizer = dataset.action_normalizer
    
    # 创建保存目录
    save_dir = opts.get("outdir", "output/meta_pick_place_results/")
    os.makedirs(save_dir, exist_ok=True)

    # 用于记录结果的列表
    all_errors = []
    all_episodes_actions = []
    
    # 准备评估循环
    for episode in range(num_episodes):
        # 从测试集中随机选择一个样本
        sample_idx = np.random.randint(0, len(dataset))
        ground_truth = dataset[sample_idx]
        gt_actions = ground_truth['actions']
        
        # 获取初始观察
        initial_obs = dataset.observations[sample_idx][0]
        print(f"Episode {episode+1}/{num_episodes}, 测试样本索引: {sample_idx}")
        
        # 归一化初始观察
        nor_obs = state_normalizer.normalize(torch.tensor(initial_obs))[0]
        
        # 准备数据均值
        datamean = torch.tensor(opts.datamean)
        
        # 创建随机生成器
        rnd = StackedRandomGenerator(torch.device('cuda'), seeds)
        
        # 准备潜变量
        latents = torch.rand(batch_size, horizon, observation_dim + action_dim, device=torch.device('cuda'))
        
        # 设置起始观察
        nor_obs_tensor = torch.tensor(nor_obs, device=torch.device('cuda'))
        
        # 可选的条件设置
        conditions = None
        if opts.get("use_labels", False):
            conditions = nor_obs_tensor.unsqueeze(0)
        
        # 使用扩散模型采样
        samples, _ = beta_sample(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
        
        # 获取采样结果
        sequence = samples.clone().cpu()
        
        # 反归一化
        un_s = state_normalizer.unnormalize(sequence[:, :, :observation_dim])
        un_a = action_normalizer.unnormalize(sequence[:, :, observation_dim:])
        
        # 获取采样的动作序列
        predicted_actions = un_a[0]
        
        # 记录本episode的actions
        episode_actions = predicted_actions.numpy()
        all_episodes_actions.append(episode_actions)
        
        # 计算与真实动作的误差
        gt_actions_tensor = gt_actions.cpu()
        action_error = torch.mean(torch.abs(predicted_actions - gt_actions_tensor)).item()
        all_errors.append(action_error)
        
        print(f"  动作预测平均误差: {action_error:.4f}")
        
        # 将预测和真实动作对比可视化
        plt.figure(figsize=(15, 8))
        
        # 可视化随机选择的6个动作维度
        if action_dim > 6:
            dims_to_plot = np.random.choice(action_dim, 6, replace=False)
        else:
            dims_to_plot = range(action_dim)
        
        for i, dim in enumerate(dims_to_plot):
            plt.subplot(2, 3, i+1)
            plt.plot(predicted_actions[:, dim].numpy(), 'r-', label='预测动作')
            plt.plot(gt_actions_tensor[:, dim].numpy(), 'b-', label='真实动作')
            plt.title(f'动作维度 {dim}')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"episode_{episode+1}_action_comparison.png"))
        plt.close()
    
    # 计算平均误差
    mean_error = np.mean(all_errors)
    std_error = np.std(all_errors)
    
    # 打印汇总结果
    print("\n===== 评估汇总 =====")
    print(f"动作预测平均误差: {mean_error:.4f} ± {std_error:.4f}")
    
    # 保存结果到文件
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump({
            "mean_error": mean_error,
            "std_error": std_error,
            "individual_errors": all_errors
        }, f, indent=2)
    
    # 统计所有动作维度的平均误差
    all_dim_errors = []
    
    # 获取所有episodes的所有动作
    all_actions = np.concatenate([actions.reshape(-1, action_dim) for actions in all_episodes_actions])
    
    # 创建动作值分布直方图
    plt.figure(figsize=(12, 8))
    plt.hist(all_actions.flatten(), bins=50, alpha=0.7, color='blue')
    plt.title('生成的动作值分布')
    plt.xlabel('动作值')
    plt.ylabel('频率')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(save_dir, "actions_distribution.png"))
    plt.close()
    
    print(f"评估结果已保存到: {save_dir}")
    
    return mean_error, std_error

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估Meta-Pick-Place任务的扩散生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--num_episodes', type=int, default=10, help='评估的轨迹数量')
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
    evaluate_meta_pick_place(opts, net, sampler_kwargs, seeds, num_episodes=args.num_episodes) 