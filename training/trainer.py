"""Main training loop."""

import os
import time
import copy
import json
import pickle
import psutil
import numpy as np
import torch
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import misc
import subprocess
from training.DiT import DiT1d, count_parameters
import matplotlib.pyplot as plt
import logging
from datetime import datetime
import shutil
import sys

from training.utils import Normalizer
from training.contact_logging import ContactTrainingLogger

class Trainer:
    def __init__(
        self,
        task_name,                      # Task name, 'maze2d' or 'hopper'
        dataset,                        # Dataset from train
        horizon             = None,      # Horizon of the trajectory
        run_dir             = '.',      # Output directory.
        network_kwargs      = {},       # Options for model and preconditioning.
        loss_kwargs         = {},       # Options for loss function.
        optimizer_kwargs    = {},       # Options for optimizer.
        augment_kwargs      = None,     # Options for augmentation pipeline, None = disable.
        seed                = 0,        # Global random seed.
        batch_size          = 32,       # Total batch size for one training iteration.
        batch_gpu           = None,     # Limit batch size per GPU, None = no limit.
        total_duration      = 2000000,  # Training duration, measured in thousands of training images.
        ema_halflife        = 500,      # Half-life of the exponential moving average (EMA) of model weights.
        ema_rampup_ratio    = 0.05,     # EMA ramp-up coefficient, None = no rampup.
        lr_rampup_duration  = 10000,    # Learning rate ramp-up duration.
        loss_scaling        = 1,        # Loss scaling factor for reducing FP16 under/overflows.
        duration_per_tick   = 10,       # Interval of progress prints.
        snapshot_ticks      = 50,       # How often to save network snapshots, None = disable.
        state_dump_ticks    = 500,      # How often to dump training state, None = disable.
        resume_pkl          = None,     # Start from the given network snapshot, None = random initialization.
        resume_state_dump   = None,     # Start from the given training state, None = reset training state.
        resume_kimg         = 0,        # Start from the given training progress.
        cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark?
        tensorboard         = False,    # Enable rank-zero TensorBoard metrics.
        contact_conditioning = False,   # Condition Lift-contact trajectories on the initial observation.
        device              = torch.device('cuda'),
    ):
        # 创建唯一的训练目录
        self.base_run_dir = run_dir
        self.run_dir = self._create_unique_run_dir()
        
        # 保存基本参数
        self.task_name = task_name
        self.network_kwargs = network_kwargs
        self.loss_kwargs = loss_kwargs
        self.optimizer_kwargs = optimizer_kwargs
        self.augment_kwargs = augment_kwargs
        self.seed = seed
        self.batch_size = batch_size
        self.batch_gpu = batch_gpu
        self.total_duration = total_duration
        self.ema_halflife = ema_halflife
        self.ema_rampup_ratio = ema_rampup_ratio
        self.lr_rampup_duration = lr_rampup_duration
        self.loss_scaling = loss_scaling
        self.duration_per_tick = duration_per_tick
        self.snapshot_ticks = snapshot_ticks
        self.state_dump_ticks = state_dump_ticks
        self.resume_pkl = resume_pkl
        self.resume_state_dump = resume_state_dump
        self.resume_kimg = resume_kimg
        self.cudnn_benchmark = cudnn_benchmark
        self.device = device
        self.tensorboard = tensorboard
        self.contact_conditioning = contact_conditioning
        self.total_trajs = 0

        # 初始化训练日志
        self._init_training_log()

        # 保存训练配置
        self._save_config()

        # 初始化随机种子
        np.random.seed((self.seed * dist.get_world_size() + dist.get_rank()) % (1 << 31))
        torch.manual_seed(np.random.randint(1 << 31))
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        # 初始化批次大小设置
        self.batch_gpu_total = self.batch_size // dist.get_world_size()
        if self.batch_gpu is None or self.batch_gpu > self.batch_gpu_total:
            self.batch_gpu = self.batch_gpu_total
        self.num_accumulation_rounds = self.batch_gpu_total // self.batch_gpu
        assert self.batch_size == self.batch_gpu * self.num_accumulation_rounds * dist.get_world_size()

        # 初始化数据集和数据加载器
        self.dataset = dataset
        if self.task_name == 'Maze2d':
            self.observation_dim = self.dataset.observation_dim
            self.action_dim = self.dataset.action_dim

            self.dataloader = iter(torch.utils.data.DataLoader(
                self.dataset, 
                batch_size=self.batch_size, 
                num_workers=0,   # 暂时设为0
                shuffle=True, 
                pin_memory=True
            ))
            self.total_trajs = len(self.dataset.path_lengths)

        elif self.task_name == 'Hopper':
            self.observation_dim = self.dataset['Trajs'].shape[2]
            self.action_dim = self.dataset['Actions'].shape[2]

            x = np.concatenate((self.dataset['Trajs'][:, :, :horizon], self.dataset['Actions'][:, :, :horizon]), axis=2)
            x = torch.FloatTensor(x).to(self.device)

            self.state_normalizer = Normalizer(x[:, :, :self.observation_dim])           
            self.action_normalizer = Normalizer(x[:, :, self.observation_dim:])           
            nor_s = self.state_normalizer.normalize(x[:, :, :self.observation_dim])
            nor_a = self.action_normalizer.normalize(x[:, :, self.observation_dim:])
            self.x_normalized = torch.cat((nor_s, nor_a), dim=2)
            self.total_trajs = self.x_normalized.shape[0]
        
        elif self.task_name == "RoboMimicLiftContact":
            self.observation_dim = self.dataset.observation_dim
            self.action_dim = self.dataset.action_dim
            self.dataloader = self._create_contact_dataloader()
            self.total_trajs = len(self.dataset)

        self.contact_logger = ContactTrainingLogger(
            self.run_dir, self.tensorboard and self.task_name == "RoboMimicLiftContact", dist.get_rank()
        )

        # 初始化网络和相关组件
        dist.print0('Constructing network...')
        self.net = DiT1d(**self.network_kwargs).to(self.device)
        self.net.train()
        self.loss_fn = dnnlib.util.construct_class_by_name(**self.loss_kwargs)
        self.augment_pipe = dnnlib.util.construct_class_by_name(**self.augment_kwargs) if self.augment_kwargs is not None else None
        self.ddp = torch.nn.parallel.DistributedDataParallel(
            self.net, 
            device_ids=[self.device], 
            find_unused_parameters=False,  # 修改为False以避免警告
            broadcast_buffers=False
        )
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)

        # 初始化优化器
        dist.print0('Setting up optimizer...')
        self.optimizer = dnnlib.util.construct_class_by_name(
            params=self.net.parameters(), 
            **self.optimizer_kwargs
        )

        # 初始化训练状态变量
        self.start_time = time.time()
        self.cur_ntraj = 0
        self.cur_tick = 0
        self.tick_start_ntraj = self.cur_ntraj
        self.tick_start_time = time.time()
        self.maintenance_time = self.tick_start_time - self.start_time
        self.stats_jsonl = None
        self.current_loss = 0.0  # 添加当前损失值记录

    def _create_unique_run_dir(self):
        """创建唯一的训练目录"""
        # 获取当前时间戳
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建目录名称
        dir_name = f"training_{timestamp}"
        
        # 构建完整路径
        run_dir = os.path.join(self.base_run_dir, dir_name)
        
        # 确保目录存在
        os.makedirs(run_dir, exist_ok=True)
        
        # 记录日志
        dist.print0(f"Created new training directory: {run_dir}")
        
        return run_dir

    def _init_training_log(self):
        """初始化训练日志"""
        # 确保日志目录存在
        os.makedirs(self.run_dir, exist_ok=True)
        
        # 创建训练日志文件
        self.training_log_file = os.path.join(self.run_dir, 'training_log.json')
        
        # 初始化训练日志
        self.training_log = []
        
        # 保存初始训练日志
        self._save_training_log()

    def _save_training_log(self):
        """保存训练日志到JSON文件"""
        if dist.get_rank() == 0:
            with open(self.training_log_file, 'w') as f:
                json.dump(self.training_log, f, indent=4)

    def _log_training_info(self, fields):
        """记录训练信息到JSON文件"""
        if dist.get_rank() == 0:
            # 解析fields字符串，提取各个字段
            fields_dict = {}
            for field in fields.split():
                if '=' in field:
                    key, value = field.split('=', 1)
                    fields_dict[key] = value
                else:
                    parts = field.split()
                    if len(parts) >= 2:
                        fields_dict[parts[0]] = parts[1]
            
            # 添加时间戳
            fields_dict['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 添加到训练日志
            self.training_log.append(fields_dict)
            
            # 保存训练日志
            self._save_training_log()

    def _save_config(self):
        """保存训练配置"""
        config = {
            'run_dir': self.run_dir,
            'network_kwargs': self.network_kwargs,
            'loss_kwargs': self.loss_kwargs,
            'optimizer_kwargs': self.optimizer_kwargs,
            'augment_kwargs': self.augment_kwargs,
            'seed': self.seed,
            'batch_size': self.batch_size,
            'batch_gpu': self.batch_gpu,
            'total_duration': self.total_duration,
            'ema_halflife': self.ema_halflife,
            'ema_rampup_ratio': self.ema_rampup_ratio,
            'lr_rampup_duration': self.lr_rampup_duration,
            'loss_scaling': self.loss_scaling,
            'duration_per_tick': self.duration_per_tick,
            'snapshot_ticks': self.snapshot_ticks,
            'state_dump_ticks': self.state_dump_ticks,
            'resume_pkl': self.resume_pkl,
            'resume_state_dump': self.resume_state_dump,
            'resume_kimg': self.resume_kimg,
            'cudnn_benchmark': self.cudnn_benchmark,
            'device': str(self.device)
        }
        
        config_path = os.path.join(self.run_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)

    def _create_contact_dataloader(self):
        return iter(torch.utils.data.DataLoader(
            self.dataset, batch_size=self.batch_gpu, num_workers=0,
            shuffle=True, pin_memory=True, drop_last=True
        ))

    def next_contact_batch(self, with_condition=False):
        try:
            batch = next(self.dataloader)
        except StopIteration:
            self.dataloader = self._create_contact_dataloader()
            batch = next(self.dataloader)
        trajectories = batch["x"].to(self.device)
        if not with_condition:
            return trajectories
        return trajectories, batch["observations"][:, 0, :].to(self.device)


    @staticmethod
    def _mean_contact_metrics(losses, contact_ratios):
        return sum(losses) / len(losses), sum(contact_ratios) / len(contact_ratios)

    def update_ema(self):
        """Update EMA model."""
        ema_halflife_nimg = self.ema_halflife
        if self.ema_rampup_ratio is not None:
            ema_halflife_nimg = min(ema_halflife_nimg, self.cur_ntraj * self.ema_rampup_ratio)
        ema_beta = 0.5 ** (self.batch_size / max(ema_halflife_nimg, 1e-8))
        for p_ema, p_net in zip(self.ema.parameters(), self.net.parameters()):
            p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

    def save_snapshot(self):
        """Save network snapshot."""
        if self.snapshot_ticks is not None and (self.cur_tick % self.snapshot_ticks == 0):
            if dist.get_rank() == 0:
                # 确保目标目录存在
                os.makedirs(self.run_dir, exist_ok=True)
                snapshot_path = os.path.join(self.run_dir, f'network-snapshot-{self.cur_nimg//1000:06d}.pkl')
                with open(snapshot_path, 'wb') as f:
                    pickle.dump(self.net, f)
                dist.print0(f'Saved network snapshot: {snapshot_path}')

    def train(self):
        """Main training loop."""
        
        dist.print0(f'Training for {self.total_trajs} trajs...')
        dist.print0()

        try:
            while True:
                # Accumulate gradients.
                self.optimizer.zero_grad(set_to_none=True)
                contact_losses = []
                contact_ratios = []
                # sample a random batch of trajectories for Hopper
                if self.task_name == 'Hopper':
                    idx = np.random.randint(0, self.total_trajs, self.batch_size) # sample a random batch of trajectories
                    traj = self.x_normalized[idx].clone()

                for round_idx in range(self.num_accumulation_rounds):
                    with misc.ddp_sync(self.ddp, (round_idx == self.num_accumulation_rounds - 1)):
                        if self.task_name == 'Maze2d':  
                            trajectories, conditions = next(self.dataloader)
                            cond = torch.cat((conditions[0], conditions[255]), dim=-1)
                        elif self.task_name == 'Hopper':
                            trajectories = traj
                            cond = None
                        elif self.task_name == "RoboMimicLiftContact":
                            if self.contact_conditioning:
                                trajectories, cond = self.next_contact_batch(with_condition=True)
                            else:
                                trajectories = self.next_contact_batch()
                                cond = None

                        loss = self.loss_fn(net=self.ddp, trajs=trajectories, labels=cond, augment_pipe=self.augment_pipe)
                        training_stats.report('Loss/loss', loss)
                        unscaled_loss = loss.mean().detach().item()
                        if self.task_name == "RoboMimicLiftContact":
                            contact_losses.append(unscaled_loss)
                            contact_ratios.append(trajectories[..., -1].float().mean().item())
                        loss = loss.sum().mul(self.loss_scaling / self.batch_gpu_total)
                        loss.backward()

                        # print(f'loss:{loss.item()}')

                # Update weights.
                for g in self.optimizer.param_groups:
                    g['lr'] = self.optimizer_kwargs['lr'] * min(self.cur_ntraj / max(self.lr_rampup_duration, 1e-8), 1)
                for param in self.net.parameters():
                    if param.grad is not None:
                        torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
                grad_norm = torch.sqrt(sum(
                    param.grad.detach().pow(2).sum()
                    for param in self.net.parameters() if param.grad is not None
                )).item()
                self.optimizer.step()
                if self.task_name == "RoboMimicLiftContact":
                    logged_loss, contact_ratio = self._mean_contact_metrics(
                        contact_losses, contact_ratios
                    )
                    metrics = torch.tensor([logged_loss, contact_ratio], device=self.device)
                    if torch.distributed.is_initialized():
                        torch.distributed.all_reduce(metrics)
                        metrics.div_(dist.get_world_size())
                    self.contact_logger.log(
                        self.cur_ntraj, metrics[0].item(), self.optimizer.param_groups[0]["lr"],
                        grad_norm, metrics[1].item()
                    )

                # Update EMA.
                self.update_ema()

                # Perform maintenance tasks once per tick.
                self.cur_ntraj += self.batch_size
                done = (self.cur_ntraj >= self.total_duration)
                if (not done) and (self.cur_tick != 0) and (self.cur_ntraj < self.tick_start_ntraj + self.duration_per_tick*10):
                    continue

                # Print status line, accumulating the same information in training_stats.
                tick_end_time = time.time()
                fields = []
                fields += [f"tick={training_stats.report0('Progress/tick', self.cur_tick):<5d}"]
                fields += [f"ntraj={training_stats.report0('Progress/ntraj', self.cur_ntraj):<9.1f}"]
                fields += [f"time={dnnlib.util.format_time(training_stats.report0('Timing/total_sec', tick_end_time - self.start_time)):<12s}"]
                fields += [f"sec/tick={training_stats.report0('Timing/sec_per_tick', tick_end_time - self.tick_start_time):<7.1f}"]
                fields += [f"sec/ntraj={training_stats.report0('Timing/sec_per_ntraj', (tick_end_time - self.tick_start_time) / (self.cur_ntraj - self.tick_start_ntraj) * 1e3):<7.2f}"]
                fields += [f"maintenance={training_stats.report0('Timing/maintenance_sec', self.maintenance_time):<6.1f}"]
                fields += [f"cpumem={training_stats.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"]
                fields += [f"gpumem={training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(self.device) / 2**30):<6.2f}"]
                fields += [f"reserved={training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(self.device) / 2**30):<6.2f}"]
                fields += [f"loss={training_stats.report0('Loss/loss', loss.item()):<6.2f}"]
                torch.cuda.reset_peak_memory_stats()
                
                # 打印到控制台
                fields_str = ' '.join(fields)
                dist.print0(fields_str)
                
                # 记录到训练日志
                self._log_training_info(fields_str)

                # Check for abort.
                if (not done) and dist.should_stop():
                    done = True
                    dist.print0()
                    dist.print0('Aborting...')

                # Save network snapshot.
                if (self.snapshot_ticks is not None) and (done or self.cur_tick % self.snapshot_ticks == 0):
                    data = dict(ema=self.ema, loss_fn=self.loss_fn, augment_pipe=self.augment_pipe)
                    for key, value in data.items():
                        if isinstance(value, torch.nn.Module):
                            value = copy.deepcopy(value).eval().requires_grad_(False)
                            misc.check_ddp_consistency(value)
                            data[key] = value.cpu()
                        del value # conserve memory
                    if dist.get_rank() == 0:
                        with open(os.path.join(self.run_dir, f'network-snapshot-{self.cur_ntraj//1000:06d}.pkl'), 'wb') as f:
                            pickle.dump(data, f)
                    del data # conserve memory

                # Save full dump of the training state.
                if (self.state_dump_ticks is not None) and (done or self.cur_tick % self.state_dump_ticks == 0) and self.cur_tick != 0 and dist.get_rank() == 0:
                    torch.save(dict(net=self.net, optimizer_state=self.optimizer.state_dict()), os.path.join(self.run_dir, f'training-state-{self.cur_ntraj//1000:06d}.pt'))

                self.cur_tick += 1
                self.tick_start_ntraj = self.cur_ntraj
                self.tick_start_time = time.time()
                self.maintenance_time = self.tick_start_time - tick_end_time

                if done:
                    break
        except Exception as e:
            dist.print0(f"Training error: {str(e)}")
            raise
        finally:
            self.contact_logger.close()