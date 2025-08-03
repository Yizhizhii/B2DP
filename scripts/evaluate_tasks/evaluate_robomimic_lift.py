import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import dnnlib
from torch_utils import distributed as dist
from training.utils import Normalizer
from environments.RoboMimicLift.robomimic_lift import RoboMimicLiftEnv
from datasets.robomimic_lift_dataset import RoboMimicLiftDataset
from training.utils import open_loop
import matplotlib.pyplot as plt
import numpy as np

# 从主评估脚本导入通用函数
from sampler import beta_sample, parse_int_list, StackedRandomGenerator

def evaluate_robomimic_lift(opts, net, sampler_kwargs, seeds, rank_batches=None):
    """RoboMimic Lift任务评估函数"""
    # 加载数据集
    dataset = RoboMimicLiftDataset(
        data_path=opts.data
    )
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    state_normalizer = dataset.state_normalizer
    action_normalizer = dataset.action_normalizer

    # 条件配置
    condition = opts.use_labels
    if condition:
        attr_dim = observation_dim
    else:
        attr_dim = None

    # 创建环境
    env = RoboMimicLiftEnv()

    # 准备日志文件
    log_path = os.path.join(opts.outdir, "log.txt")
    os.makedirs(opts.outdir, exist_ok=True)
    with open(log_path, 'w') as log_file:
        log_file.write("Epoch,MaxReward,MinReward,AvgReward,SuccessRate,TotalTrajectories\n")

    # 迭代多个epoch进行评估
    s_count = 0
    epoch = 0
    epoch_rewards = []
    while epoch < 100:
        best_reward = 0
        success_count = 0
        total_count = 0

        # 记录每次采样的指标
        
        epoch_success = []

        # 重置环境
        start = env.reset()

        # 准备数据均值
        datamean = torch.tensor(opts.datamean)

        # 采样轨迹
        saved_count = 0
        all_trajectories = []
        all_actions = []
        
        while saved_count < 1:
            a = []    
            for i in range(2000):
                start = env.reset()
                rnd = StackedRandomGenerator(torch.device('cuda'), seeds)
                # 准备潜变量：完全随机初始化
                latents1 = torch.rand(1, 64, observation_dim + action_dim, device=torch.device('cuda'))
                
                # 如果使用条件生成
                if condition:
                    # 设置起始状态作为条件
                    s0 = state_normalizer.normalize(torch.tensor(start.copy()))
                    conditions = s0.unsqueeze(0).to(torch.device('cuda'))
                else:
                    conditions = None
                
                # 使用Beta扩散采样器生成样本
                samples, _ = beta_sample(net, latents1, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
                
                # 保存原始采样结果
                sequence = samples.clone().cpu()

                # 对状态进行反归一化
                un_s = state_normalizer.unnormalize(sequence[:, :, :observation_dim])
                un_a = action_normalizer.unnormalize(sequence[:, :, observation_dim:])

                # print(f'un_a: {un_a[0][40][-1]}')
                a.append(un_a[0][40][-1])
            print(f'a: {a}')

            print(f"\n===== 保存数据到文件 =====")
            
            # 1. 保存为numpy数组格式(.npy)
            a_array = np.array(a)
            npy_file = os.path.join(opts.outdir, 'bdp_data.npy')
            np.save(npy_file, a_array)
            print(f"已保存为numpy数组: {npy_file}")
            

            
            # Set font parameters
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            # Create figure
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Calculate statistical information
            a_array = np.array(a)
            mean_val = np.mean(a_array)
            std_val = np.std(a_array)
            min_val = np.min(a_array)
            max_val = np.max(a_array)
            
            print(f"Statistical Information:")
            print(f"  Mean: {mean_val:.6f}")
            print(f"  Standard Deviation: {std_val:.6f}")
            print(f"  Minimum: {min_val:.6f}")
            print(f"  Maximum: {max_val:.6f}")
            print(f"  Data Range: {max_val - min_val:.6f}")
            
            # Plot histogram with more bins to show fine distribution
            n_bins = 30
            counts, bins, patches = ax.hist(a, bins=n_bins, density=True, alpha=0.7, 
                                          color='skyblue', edgecolor='black', linewidth=0.8)
            
            # Set x-axis ticks to show sufficient decimal places
            # Dynamically adjust tick density based on data range
            data_range = max_val - min_val
            if data_range < 0.01:  # If range is very small, show more decimal places
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.5f}'))
                # Set denser ticks
                tick_range = np.linspace(min_val * 0.999, max_val * 1.001, 8)
            elif data_range < 0.1:
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.4f}'))
                tick_range = np.linspace(min_val * 0.99, max_val * 1.01, 10)
            else:
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.3f}'))
                tick_range = np.linspace(min_val * 0.95, max_val * 1.05, 12)
            
            ax.set_xticks(tick_range)
            
            # Add vertical line for mean
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_val:.5f}')
            
            # Add standard deviation range
            ax.axvline(mean_val - std_val, color='orange', linestyle=':', linewidth=1.5, 
                      label=f'Mean ± Std Dev')
            ax.axvline(mean_val + std_val, color='orange', linestyle=':', linewidth=1.5)
            
            # Set title and labels
            ax.set_title(f'Action Value Distribution Histogram\n(Step 40, Last Dimension)', fontsize=14, fontweight='bold')
            ax.set_xlabel('Action Value', fontsize=12)
            ax.set_ylabel('Probability Density', fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Rotate x-axis labels to prevent overlap
            plt.xticks(rotation=45)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save figure
            output_path = os.path.join(opts.outdir, 'action_distribution_histogram.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Histogram saved to: {output_path}")
            
            # Display figure
            plt.show()
            
            exit(0)

            # 处理动作：将最后两维one-hot编码转为-1或1
            gripper_state = torch.argmax(un_a[:, :, -2:], dim=-1) * 2 - 1  # 0->-1, 1->1
            # 替换最后两维为单一的抓取器状态
            un_a = torch.cat([un_a[:, :, :-2], gripper_state.unsqueeze(-1)], dim=-1)

            # print(f'un_a2: {un_a}')

            # 准备轨迹和动作
            sampled_traj = un_s[0]
            actions = un_a[0]

            all_trajectories.append(sampled_traj.clone())
            all_actions.append(actions.clone())

            # 创建保存目录
            od = os.path.join(opts.outdir, f"epoch-{epoch}")
            os.makedirs(od, exist_ok=True)

            # 使用开环控制器评估轨迹
            # 一次性获取整个动作序列 ！！！
            actions_sequence =  actions
            actions_history = []
            states_history = [] 
            total_reward = 0
            success = False
            height_threshold = 0.85

            # 重置环境，准备执行动作序列
            current_state = start.copy()
            # env.reset_to_state(start)
            # print(f'start: {start}')
            print("\n轨迹执行过程:")
            print(f"  初始状态概要: 物体位置={start[:3]}")
            # env.reset_to_state(current_state)
            
            # 依次执行动作序列
            step_count = 0
            H = 64  # 最大步数
            for action in actions_sequence:
                next_state, reward, done, trunc, info = env.step(action.cpu().numpy())
                actions_history.append(action.clone())
                states_history.append(next_state.copy())
                
                # 打印关键状态信息
                print(f"  步骤 {step_count+1}: 抓取状态={action[-1]:.0f} (1=抓取,-1=释放), "
                      f"物体高度={next_state[2]:.4f}")
                
                step_count += 1

                # 检查物体高度是否超过阈值
                if next_state[2] > height_threshold:
                    print(f"✅ Episode {saved_count+1} 提前结束! 物体已达到目标高度")
                    # 设置奖励为剩余步数
                    total_reward = H - step_count
                    break
                
                # 检查是否提前完成
                if done or trunc or info.get("success", False):
                    print(f"✅ Episode {saved_count+1} 提前结束! (环境返回的成功信号)")
                    break

            # 记录指标
            H = 64

            gripper_closed = actions_history[-1][-1] > 0  # 最后状态抓取器是否闭合
            if len(states_history) > 0:
                obj_height = states_history[-1][2]  # Z坐标通常是第13个索引(索引12)
            else:
                obj_height = 0.0

            if gripper_closed and obj_height > height_threshold and step_count <= H:
                success = True
                success_count += 1
                epoch_rewards.append(total_reward)  # 使用新的奖励计算方式
                epoch_success.append(success)
                s_count += 1
                print(f"✅ Episode {saved_count+1} 成功! 物体高度: {obj_height:.4f}, 抓取状态: 已闭合, 步数: {step_count}/{H}, 总奖励: {total_reward:.2f}")
            else:
                fail_reason = []
                if not gripper_closed:
                    fail_reason.append("抓取器未闭合")
                if obj_height <= height_threshold:
                    fail_reason.append("物体高度不足")
                if step_count >= H:
                    fail_reason.append("步数超限")
                
                print(f"❌ Episode {saved_count+1} 失败. 物体高度: {obj_height:.4f}, 抓取状态: {'已闭合' if gripper_closed else '未闭合'}, 步数: {step_count}/{H}")
                print(f"   失败原因: {', '.join(fail_reason)}")
            
            total_count += 1
            saved_count += 1

            # 更新最佳指标
            if reward >= best_reward:
                best_reward = reward


        # 计算统计指标
        success_rate = success_count / total_count if total_count > 0 else 0
        max_reward = max(epoch_rewards) if epoch_rewards else 0
        min_reward = min(epoch_rewards) if epoch_rewards else 0
        avg_reward = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0

        epoch += 1
        """ 
        print(f"    第{epoch}个Epoch完成。")
        print(f"   奖励   — 最大: {max_reward:.2f}, 最小: {min_reward:.2f}, 平均: {avg_reward:.2f}")
        print(f"   成功率: {success_rate*100:.1f}% ({success_count}/{total_count})") """

        """         
        # 将统计指标写入日志
        with open(log_path, 'a') as log_file:
            log_file.write(
                f"{epoch},"
                f"{max_reward:.2f},{min_reward:.2f},{avg_reward:.2f},"
                f"{success_rate*100:.1f},{total_count}\n"
            ) 
        """

    print(f'总得分: {sum(epoch_rewards)}，平均得分: {sum(epoch_rewards)/s_count:.2f}')
    print(f"成功次数: {s_count}, 总次数: {epoch}, 成功率: {s_count*100/epoch:.1f}%")
    return success_rate, avg_reward, total_count

# 如果直接运行此脚本
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估RoboMimic Lift任务的扩散生成模型')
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
    evaluate_robomimic_lift(opts, net, sampler_kwargs, seeds) 