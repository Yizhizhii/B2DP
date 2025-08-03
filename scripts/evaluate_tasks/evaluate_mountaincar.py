
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import dnnlib
import gymnasium as gym
from torch_utils import distributed as dist
from training.utils import Normalizer
from datasets.mountaincar_dataset import MountainCarDataset

# 从工具模块导入通用函数
from sampler import (
    beta_sample, parse_int_list, 
    StackedRandomGenerator
)

def evaluate_mountaincar(opts, net, sampler_kwargs, seeds, batch_size=1, num_episodes=100, sample_first_action=False):
    """MountainCar任务评估函数"""
    
    # 加载数据集
    dataset = MountainCarDataset(
        data_path=opts.get("data", "/root/autodl-tmp/BetaDiffuser/environments/MountainCar/datasets/MountainCar-v0/teacher.jsonl")
    )
    
    # 获取数据维度
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    horizon = dataset.horizon
    
    # 获取归一化器
    state_normalizer = dataset.state_normalizer
    action_normalizer = dataset.action_normalizer
    
    # 创建保存目录
    save_dir = opts.get("outdir", "output/mountaincar_results/")
    os.makedirs(save_dir, exist_ok=True)
    
    # 如果需要采样第一个动作分布
    if sample_first_action:
        print("\n===== 开始采样第一个动作的分布 (5000次) =====")
        
        # 创建环境来获取初始状态
        env = gym.make("MountainCar-v0")
        obs, _ = env.reset()
        env.close()
        
        # 归一化初始观察
        nor_obs = state_normalizer.normalize(torch.tensor(obs))[0]
        
        # 准备数据均值
        datamean = torch.tensor(opts.datamean)
        
        # 记录所有第一个动作
        first_actions = []
        first_discrete_actions = []
        
        # 进行5000次采样
        total_samples = 5000
        for i in range(total_samples):
            if i % 100 == 0:
                print(f"正在采样: {i}/{total_samples}")
                
            # 创建随机生成器，每次使用不同的种子
            rnd = StackedRandomGenerator(torch.device('cuda'), [seeds[0] + i])
            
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
            un_a = action_normalizer.unnormalize(sequence[:, :, observation_dim:])
            
            # 只获取第一个动作
            first_action = un_a[0, 0].item()
            first_actions.append(first_action)
            
            # 将连续动作转为离散动作
            #discrete_action = int(np.round(first_action + 1))  # -1->0, 0->1, 1->2
            #discrete_action = np.clip(discrete_action, 0, 2)  # 确保动作在有效范围内
            discrete_action = first_action
            first_discrete_actions.append(discrete_action)
        
        # 统计第一个连续动作的分布
        plt.figure(figsize=(12, 8))
        plt.hist(first_actions, bins=50, alpha=0.7, color='blue')
        plt.title('第一个连续动作值分布 (5000次采样)')
        plt.xlabel('动作值')
        plt.ylabel('频率')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig(os.path.join(save_dir, "first_continuous_action_distribution.png"))
        
        # 统计第一个离散动作的分布
        action_counts = np.bincount(first_discrete_actions, minlength=3)
        action_labels = ['左(0)', '不动(1)', '右(2)']
        
        plt.figure(figsize=(10, 6))
        plt.bar(action_labels, action_counts, color=['red', 'green', 'blue'])
        plt.title('第一个离散动作分布 (5000次采样)')
        plt.xlabel('动作类型')
        plt.ylabel('频率')
        for i, count in enumerate(action_counts):
            plt.text(i, count + 5, str(count), ha='center')
        plt.grid(True, linestyle='--', alpha=0.5, axis='y')
        plt.savefig(os.path.join(save_dir, "first_discrete_action_distribution.png"))
        
        # 保存原始数据
        np.save(os.path.join(save_dir, "first_actions.npy"), np.array(first_actions))
        np.save(os.path.join(save_dir, "first_discrete_actions.npy"), np.array(first_discrete_actions))
        
        print(f"第一个动作的分布已保存到: {save_dir}")
        print(f"离散动作分布: {action_counts}")
        
        # 返回统计数据
        return action_counts / total_samples, np.mean(first_actions), np.std(first_actions), action_counts
    
    # 创建环境
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    
    # 用于记录结果的列表
    success_count = 0
    all_rewards = []
    all_steps = []
    successful_rewards = []  # 记录成功轮次的奖励
    total_successful_reward = 0  # 成功轮次的总奖励
    
    # 记录所有episodes的actions
    all_episodes_actions = []
    all_episodes_discrete_actions = []
    
    # 准备评估循环
    for episode in range(num_episodes):
        # 重置环境
        obs, _ = env.reset()
        print(f"Episode {episode+1}/{num_episodes}, initial state: {obs}")
        
        # 归一化初始观察
        nor_obs = state_normalizer.normalize(torch.tensor(obs))[0]
        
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

        #print(f"un_a: {un_a.min()}, {un_a.max()}")
        
        # 获取采样的动作序列
        actions = un_a[0]
        #print(f"actions: {actions}")

        # 记录本episode的actions
        episode_actions = actions.numpy()
        all_episodes_actions.append(episode_actions)
        
        # 判断action是否在有效范围内
        valid_actions = True
        for action_val in episode_actions:
            if action_val < -1.01 or action_val > 1.01:
                valid_actions = False
                print(f"❌ 检测到无效动作值: {action_val}，超出[-1, 1]范围，本轮自动判定为失败")
                break
        
        # 如果存在无效动作，则直接判定为失败
        if not valid_actions:
            all_rewards.append(-200)  # 添加一个较差的奖励
            all_steps.append(horizon)  # 添加最大步数作为失败的步数
            
            # 记录一下完整的失败序列作为本轮的动作
            episode_discrete_actions = [0] * horizon  # 可以用任意动作填充，因为实际不会执行
            all_episodes_discrete_actions.append(episode_discrete_actions)
            
            # 跳过当前episode的执行
            print(f"❌ Episode {episode+1} 失败 (无效动作).")
            continue
        
        # 执行采样的动作序列
        done = False
        total_reward = 0
        step_count = 0
        frames = []
        episode_discrete_actions = []
        
        # 获取初始帧
        frame = env.render()
        frames.append(frame)
        
        # 执行轨迹
        while not done and step_count < horizon:
            # 将连续动作转回离散动作
            continuous_action = actions[step_count].item()
            discrete_action = int(np.round(continuous_action + 1))  # -1->0, 0->1, 1->2
            discrete_action = np.clip(discrete_action, 0, 2)  # 确保动作在有效范围内
            
            # 记录离散动作
            episode_discrete_actions.append(discrete_action)
            
            # 执行动作
            obs, reward, terminated, truncated, _ = env.step(discrete_action)
            
            # 记录结果
            total_reward += reward
            step_count += 1
            done = terminated or truncated
            
            # 获取渲染帧
            frame = env.render()
            frames.append(frame)
            
            # 打印当前状态
            print(f"  Step {step_count}: Action={discrete_action}, State={obs}, Reward={reward}, Done={done}")
        
        # 将本episode的离散动作添加到总列表
        all_episodes_discrete_actions.append(episode_discrete_actions)
        
        # 检查是否成功
        if obs[0] >= env.unwrapped.goal_position:
            success = True
            success_count += 1
            total_successful_reward += total_reward
            successful_rewards.append(total_reward)
            print(f"✅ Episode {episode+1} 成功! 步数: {step_count}, 累计奖励: {total_reward:.2f}")
        else:
            success = False
            print(f"❌ Episode {episode+1} 失败. 步数: {step_count}, 累计奖励: {total_reward:.2f}")
        
        # 记录结果
        all_rewards.append(total_reward)
        all_steps.append(step_count)
        
        """ # 保存轨迹为GIF
        if len(frames) > 0 and episode < 10:  # 只保存前10个episode的GIF以节省空间
            from PIL import Image
            save_path = os.path.join(save_dir, f"episode_{episode+1}_{'success' if success else 'fail'}.gif")
            frames_pil = [Image.fromarray(frame) for frame in frames]
            frames_pil[0].save(
                save_path,
                save_all=True,
                append_images=frames_pil[1:],
                duration=100,  # 每帧显示时间(ms)
                loop=0  # 无限循环
            )
            print(f"轨迹已保存到: {save_path}") """
    
    # 打印汇总结果
    success_rate = success_count / num_episodes
    avg_reward = sum(all_rewards) / num_episodes
    avg_steps = sum(all_steps) / num_episodes
    
    # 计算成功轮的平均得分
    avg_successful_reward = 0
    if success_count > 0:
        avg_successful_reward = total_successful_reward / success_count
    
    print("\n===== 评估汇总 =====")
    print(f"成功率: {success_rate*100:.2f}% ({success_count}/{num_episodes})")
    print(f"平均奖励: {avg_reward:.2f}")
    print(f"平均步数: {avg_steps:.2f}")
    print(f"成功轮平均得分: {avg_successful_reward:.2f}")
    
    # 保存结果到文件
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump({
            "success_rate": success_rate,
            "avg_reward": avg_reward,
            "avg_steps": avg_steps,
            "avg_successful_reward": avg_successful_reward,
            "success_count": success_count,
            "total_successful_reward": total_successful_reward,
            "individual_rewards": all_rewards,
            "individual_steps": all_steps,
            "successful_rewards": successful_rewards
        }, f, indent=2)
    
    # 统计连续动作分布
    plt.figure(figsize=(12, 8))
    all_continuous_actions = np.concatenate(all_episodes_actions)
    plt.hist(all_continuous_actions, bins=50, alpha=0.7, color='blue')
    plt.title('连续动作值分布')
    plt.xlabel('动作值')
    plt.ylabel('频率')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(save_dir, "continuous_actions_distribution.png"))
    
    # 统计离散动作分布
    all_discrete_actions = np.concatenate(all_episodes_discrete_actions)
    action_counts = np.bincount(all_discrete_actions, minlength=3)
    action_labels = ['左(0)', '不动(1)', '右(2)']
    
    plt.figure(figsize=(10, 6))
    plt.bar(action_labels, action_counts, color=['red', 'green', 'blue'])
    plt.title('离散动作分布')
    plt.xlabel('动作类型')
    plt.ylabel('频率')
    for i, count in enumerate(action_counts):
        plt.text(i, count + 5, str(count), ha='center')
    plt.grid(True, linestyle='--', alpha=0.5, axis='y')
    plt.savefig(os.path.join(save_dir, "discrete_actions_distribution.png"))
    
    # 绘制每个episode的动作分布热图（只展示前20个episode以保持可读性）
    display_episodes = min(20, num_episodes)
    plt.figure(figsize=(14, 10))
    # 填充所有episode的离散动作到相同长度
    max_steps = max(len(actions) for actions in all_episodes_discrete_actions[:display_episodes])
    discrete_actions_matrix = np.ones((display_episodes, max_steps)) * -1  # -1表示无动作
    for i, actions in enumerate(all_episodes_discrete_actions[:display_episodes]):
        discrete_actions_matrix[i, :len(actions)] = actions
    
    plt.imshow(discrete_actions_matrix, aspect='auto', interpolation='none', cmap='viridis')
    plt.colorbar(label='动作值(0:左, 1:不动, 2:右, -1:无动作)')
    plt.title(f'前{display_episodes}个Episode的动作序列')
    plt.xlabel('步骤')
    plt.ylabel('Episode')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "actions_heatmap.png"))
    
    # 绘制成功率情况
    plt.figure(figsize=(10, 6))
    episode_outcomes = [1 if reward in successful_rewards else 0 for reward in all_rewards]
    cumulative_success_rate = np.cumsum(episode_outcomes) / np.arange(1, num_episodes + 1)
    plt.plot(range(1, num_episodes + 1), cumulative_success_rate, 'b-', label='累计成功率')
    plt.axhline(y=success_rate, color='r', linestyle='--', label=f'最终成功率: {success_rate:.2f}')
    plt.title('累计成功率随Episode变化')
    plt.xlabel('Episode')
    plt.ylabel('成功率')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "success_rate_curve.png"))
    
    print(f"动作分布图已保存到: {save_dir}")
    
    env.close()
    return success_rate, avg_reward, avg_steps, avg_successful_reward

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估MountainCar任务的扩散生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--num_episodes', type=int, default=100, help='评估的轨迹数量')
    parser.add_argument('--sample_first_action', action='store_true', help='只采样5000次第一个动作的分布')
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
    evaluate_mountaincar(opts, net, sampler_kwargs, seeds, num_episodes=args.num_episodes, sample_first_action=args.sample_first_action) 