import os
import re
import json
import torch
import dnnlib
from torch_utils import distributed as dist
import numpy as np
import argparse

from training.trainer import Trainer
from datasets import GoalDataset
from datasets.pusht_dataset import PushTDataset
from datasets.quadcopter_dataset import QuadcopterDataset
from datasets.hopper_dataset import HopperDataset
from datasets.walker2d_dataset import Walker2DDataset
from datasets.mountaincar_dataset import MountainCarDataset
from datasets.meta_pick_place_dataset import MetaPickPlaceDataset
from datasets.robomimic_lift_dataset import RoboMimicLiftDataset
from datasets.robomimic_can_dataset import RoboMimicCanDataset

def main():
    dist.init()

    # Setup argument parser
    parser = argparse.ArgumentParser(description='训练扩散生成模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--dry-run', dest='dry_run', action='store_true', help='打印配置并退出')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        opts = dnnlib.EasyDict(json.load(f))
        dist.print0(opts)

    # Initialize configuration dict
    c = dnnlib.EasyDict()

    # Set some required parameters
    c.run_dir = opts.outdir
    c.network_kwargs = dnnlib.EasyDict()
    c.loss_kwargs = dnnlib.EasyDict()
    c.optimizer_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', lr=opts.lr, betas=[0.9,0.999], eps=1e-8)

    # Initialize dataset
    if opts.Task == "Maze2d":
        dataset = GoalDataset(
            env='maze2d-umaze-v1',
            horizon=256,
            normalizer='LimitsNormalizer',
            preprocess_fns=['maze2d_set_terminals'],
            use_padding=False,
            max_path_length=40000,
        )
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        if opts.cond:
            attr_dim = observation_dim * 2
        else:
            attr_dim = None

        actions = dataset.fields['actions']
        vals = np.asarray(actions).ravel()      # 展平到一维

        print(f"actions.min: {vals.min()}, actions.max: {vals.max()}")

        # 以 10 个等宽区间（[-1,-0.8),[-0.8,-0.6),…,[0.8,1]）为例
        bins = np.linspace(-1.0, 1.0, 11)
        counts, edges = np.histogram(vals, bins=bins)

        total = counts.sum()
        for i in range(len(counts)):
            print(f"[{edges[i]:.2f}, {edges[i+1]:.2f}): "
                f"{counts[i]} / {total} = {counts[i]/total*100:.1f}%")


        dataloader = iter(torch.utils.data.DataLoader(
                dataset, 
                batch_size=64, 
                num_workers=0,   # 暂时设为0
                shuffle=True, 
                pin_memory=True
            ))

        exit(0)
            
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim,  
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )

    elif opts.Task == "Hopper":
        dataset = HopperDataset(
            data_path = opts.data,
            horizon = opts.H
        )
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim

        if opts.cond:
            attr_dim = dataset.attr_dim
            attr = dataset.attr_normalized
            x = dataset.x_normalized
        else:
            attr_dim = None
            attr = None
        
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim, 
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )

    elif opts.Task == "Walker2D":
        dataset = Walker2DDataset(
            data_path = opts.data,
            horizon = opts.H
        )
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim

        print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")

        if opts.cond:
            attr_dim = dataset.attr_dim
            attr = dataset.attr_normalized
            x = dataset.x_normalized
        else:
            attr_dim = None
            attr = None
        
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim, 
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )

    elif opts.Task == "PushT":
        dataset = PushTDataset(
            data_path=opts.data
        )
        # 获取数据维度
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")
        if opts.cond:
            attr_dim = observation_dim + action_dim
        else:
            attr_dim = None

    elif opts.Task == "Quadcopter":
        dataset = QuadcopterDataset(
            data_path=opts.data
        )
        # 获取数据维度
        observation_dim = dataset.state_dim
        action_dim = dataset.action_dim

        # stats = dataset.get_stats()

        if opts.cond:
            attr_dim = observation_dim
        else:
            attr_dim = None

    elif opts.Task == "MountainCar":
        dataset = MountainCarDataset(
            data_path=opts.data
        )
        # 获取数据维度
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")
        
        if opts.cond:
            # 如果是条件生成，使用状态作为条件
            attr_dim = observation_dim
        else:
            attr_dim = None
        
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim, 
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )
        
    elif opts.Task == "MetaPickPlace":
        dataset = MetaPickPlaceDataset(
            data_path=opts.data,
            horizon=opts.H
        )
        # 获取数据维度
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")
        
        if opts.cond:
            # 如果是条件生成，使用观察作为条件
            attr_dim = observation_dim
        else:
            attr_dim = None
        
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim, 
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )

    elif opts.Task == "RoboMimicLift":
        dataset = RoboMimicLiftDataset(
            data_path=opts.data,
            horizon=None
        )
        # 获取数据维度
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")
        
        if opts.cond:
            # 如果是条件生成，使用观察作为条件
            attr_dim = observation_dim
        else:
            attr_dim = None
        
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim, 
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )

    elif opts.Task == "RoboMimicCan":
        dataset = RoboMimicCanDataset(
            data_path=opts.data,
            horizon=opts.H
        )
        # 获取数据维度
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")
        
        if opts.cond:
            # 如果是条件生成，使用观察作为条件
            attr_dim = observation_dim
        else:
            attr_dim = None
        
        c.network_kwargs.update(
            x_dim = observation_dim + action_dim, 
            attr_dim = attr_dim, 
            d_model = 384, 
            n_heads = 6, 
            depth = 12,
            dropout=0.1
        )





    # Network architecture


    # Preconditioning & loss function
    if opts.precond == 'betadiff':
        c.loss_kwargs.class_name = 'training.loss.BetaDiffLoss'
        c.loss_kwargs.eta = opts.eta
        c.loss_kwargs.sigmoid_start = opts.sigmoid_start
        c.loss_kwargs.sigmoid_end = opts.sigmoid_end
        c.loss_kwargs.sigmoid_power = opts.sigmoid_power
        c.loss_kwargs.Scale = opts.Scale
        c.loss_kwargs.Shift = opts.Shift  
        c.loss_kwargs.lossType = opts.lossType
    elif opts.precond == 'dirichlet':
        # 使用Dirichlet损失函数
        c.loss_kwargs.class_name = 'training.dirichlet_loss.StickBreakingDirichletLoss'
        c.loss_kwargs.eta = opts.eta
        c.loss_kwargs.sigmoid_start = opts.sigmoid_start
        c.loss_kwargs.sigmoid_end = opts.sigmoid_end
        c.loss_kwargs.sigmoid_power = opts.sigmoid_power
        c.loss_kwargs.Scale = opts.Scale
        c.loss_kwargs.Shift = opts.Shift  
        c.loss_kwargs.lossType = opts.lossType
        
        # 额外的Dirichlet特有参数
        if hasattr(opts, 'constraint_dims'):
            c.loss_kwargs.constraint_dims = opts.constraint_dims
        if hasattr(opts, 'constraint_sum'):
            c.loss_kwargs.constraint_sum = opts.constraint_sum
    else:
        raise ValueError(f"不支持的预处理方式: {opts.precond}")

    # Training options
    c.total_duration = max(int(opts.duration * 15000), 1) # 200*5000=1,000,000
    c.ema_halflife = int(opts.ema * 1000)
    c.update(batch_size=opts.batch, batch_gpu=opts.batch_gpu)
    c.update(loss_scaling=opts.ls, cudnn_benchmark=opts.bench)
    c.update(duration_per_tick=opts.tick, snapshot_ticks=opts.snap, state_dump_ticks=opts.dump)

    # Random seed
    if opts.seed is not None:
        c.seed = opts.seed
    else:
        seed = torch.randint(1 << 31, size=[], device=torch.device('cuda'))
        torch.distributed.broadcast(seed, src=0)
        c.seed = int(seed)

    # Print training options
    if opts.dry_run:
        print('Training options:')
        print(json.dumps(c, indent=2))
        return

    # Create trainer and start training
    if opts.Task == "Maze2d":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, run_dir=opts.outdir, **c)
    elif opts.Task == "Hopper":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, horizon=opts.H, condition = opts.cond, run_dir=opts.outdir, **c)
    elif opts.Task == "Walker2D":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, horizon=opts.H, condition = opts.cond, **c)
    elif opts.Task == "PushT":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, run_dir=opts.outdir, **c)
    elif opts.Task == "Quadcopter":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, run_dir=opts.outdir, **c)
    elif opts.Task == "MountainCar":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, horizon=opts.H, condition=opts.cond, run_dir=opts.outdir, **c)
    elif opts.Task == "MetaPickPlace":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, horizon=opts.H, condition=opts.cond, run_dir=opts.outdir, **c)
    elif opts.Task == "RoboMimicLift":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, horizon=opts.H, condition=opts.cond, **c)
    elif opts.Task == "RoboMimicCan":
        trainer = Trainer(task_name=opts.Task, dataset=dataset, horizon=opts.H, condition=opts.cond, **c)
    trainer.train()

if __name__ == "__main__":
    main() 