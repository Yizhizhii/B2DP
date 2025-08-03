
import os
import pickle
import json
import argparse
import dnnlib
from torch_utils import distributed as dist
from datasets.robomimic_lift_dataset import RoboMimicLiftDataset

# 导入各任务的评估函数
from evaluate_utils import parse_int_list
from evaluate_hopper import evaluate_hopper
from evaluate_quadcopter import evaluate_quadcopter
from evaluate_pusht import evaluate_pusht
from evaluate_maze2d import evaluate_maze2d
from evaluate_robomimic_lift import evaluate_robomimic_lift

def main():
    """主评估函数，根据配置选择要评估的任务"""
    parser = argparse.ArgumentParser(description='评估基于扩散的生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--task', type=str, default=None, help='指定要运行的任务 (Hopper, Quadcopter, PushT, Maze2d, RoboMimicLift)')
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        opts = dnnlib.EasyDict(json.load(f))
    
    # 如果命令行指定了任务，则覆盖配置中的任务
    if args.task is not None:
        opts.task = args.task

    # 初始化分布式环境
    dist.init()
    
    # 解析种子
    seeds = parse_int_list(opts.seeds)
    num_batches = ((len(seeds) - 1) // (opts.max_batch_size * dist.get_world_size()) + 1) * dist.get_world_size()
    all_batches = torch.as_tensor(seeds).tensor_split(num_batches)
    rank_batches = all_batches[dist.get_rank() :: dist.get_world_size()]

    if dist.get_rank() != 0:
        torch.distributed.barrier()

    dist.print0(f'从"{opts.network}"加载网络...')
    with dnnlib.util.open_url(opts.network, verbose=(dist.get_rank() == 0)) as f:
        net = pickle.load(f)['ema'].to(torch.device('cuda'))

    if dist.get_rank() == 0:
        torch.distributed.barrier()

    dist.print0(f'生成{len(seeds)}个样本到"{opts.outdir}"...')

    # 从网络目录读取训练参数
    condition = opts.use_labels
    eta = opts['loss_kwargs']['eta']
    Scale = opts['loss_kwargs']['Scale']
    Shift = opts['loss_kwargs']['Shift']
    lossType = opts['loss_kwargs']['lossType']
    sigmoid_start = opts['loss_kwargs']['sigmoid_start']
    sigmoid_end = opts['loss_kwargs']['sigmoid_end']
    sigmoid_power = opts['loss_kwargs']['sigmoid_power']

    # 准备采样器参数
    sampler_kwargs = {
        'num_steps': opts.num_steps,
        'eta': eta,
        'Scale': Scale,
        'Shift': Shift,
        'sigmoid_start': sigmoid_start,
        'sigmoid_end': sigmoid_end,
        'sigmoid_power': sigmoid_power
    }

    # 根据配置选择采样器类型
    sampler_type = opts.get('sampler', 'beta')
    dist.print0(f'使用采样器: {sampler_type}')
    print(f'采样器参数: eta={eta}, sigmoid_start={sigmoid_start}, sigmoid_end={sigmoid_end}, sigmoid_power={sigmoid_power}, Scale={Scale}, Shift={Shift}, num_steps={opts.num_steps}')

    # 确保输出目录存在
    os.makedirs(opts.outdir, exist_ok=True)

    # 根据任务类型选择评估函数
    if opts.task == 'Hopper':
        evaluate_hopper(opts, net, sampler_kwargs, seeds)
    elif opts.task == 'Quadcopter':
        evaluate_quadcopter(opts, net, sampler_kwargs, seeds)
    elif opts.task == 'PushT':
        evaluate_pusht(opts, net, sampler_kwargs, seeds)
    elif opts.task == 'Maze2d':
        evaluate_maze2d(opts, net, sampler_kwargs, seeds, rank_batches)
    elif opts.task == 'RoboMimicLift':
        evaluate_robomimic_lift(opts, net, sampler_kwargs, seeds, rank_batches)
    else:
        dist.print0(f'未知任务类型: {opts.task}')

    torch.distributed.barrier()
    dist.print0('完成。')

if __name__ == "__main__":
    import torch  # 确保torch被导入
    main() 