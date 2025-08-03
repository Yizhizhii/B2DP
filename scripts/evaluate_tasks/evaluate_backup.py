# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Generate samples for the Hopper task using a diffusion-based generative model.
This version adapts the original image generation code to initialize latents as random noise
instead of using CIFAR10 statistics, and it saves outputs labeled for the Hopper task.
Adjust further as needed for your exact Hopper data/visualization requirements.
"""

import os
import io
import re
import pickle
import numpy as np
import torch
import PIL.Image
import dnnlib
import tqdm
import time
from torch_utils import distributed as dist
from torch.distributions import Gamma
from torch.distributions import Beta
import json
import contextlib
from training.utils import Normalizer
import matplotlib.pyplot as plt
import datasets as datasets
import argparse
from datetime import datetime

from PIL import Image


# import gymnasium as gym
# import gym_pusht

from datasets.pusht_dataset import PushTDataset
from Quadcopter.quadcopter import QuadcopterEnv
from datasets.quadcopter_dataset import QuadcopterDataset
from training.utils import open_loop, A_loop

from Hopper.hopper import HopperEnv
from datasets.hopper_dataset import HopperDataset

from datasets import GoalDataset
from training.rendering import Maze2dRenderer

from torch.nn.functional import logsigmoid

# 导入Stick-Breaking Dirichlet采样器
from dirichlet_sampler import sbd_sampler
from training.stick_breaking import (
    stick_break, 
    normalize_simplex,
    scale_simplex,
    log_gamma
)

#----------------------------------------------------------------------------
MIN = torch.finfo(torch.float32).tiny
EPS = torch.finfo(torch.float32).eps

#----------------------------------------------------------------------------
# Beta diffusion sampler.
def sigma_sigma(t, beta_d=26.0, beta_min=0.1):
    t = torch.as_tensor(t)
    return (0.5 * beta_d * (t ** 2) + beta_min * t).expm1().sqrt()

def alpha_alpha(t, beta_d=26.0, beta_min=0.1):
    t = torch.as_tensor(t)
    return (-0.5 * beta_d * (t ** 2) - beta_min * t).exp()   

def log_alpha_log_alpha(t, beta_d=26.0, beta_min=0.1):
    t = torch.as_tensor(t)
    return -0.5 * beta_d * (t ** 2) - beta_min * t 

def bd_sampler(
    net, latents, labels=None, randn_like=torch.randn_like,
    num_steps=None, alpha_min=None, eta=None, sigmoid_start=None, sigmoid_end=None, sigmoid_power=None, start_step=None, Scale=None, Shift=None
):
    if num_steps > 350:
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
        t_steps = 1 - step_indices / (num_steps - 1) * (1 - 1e-5)
        t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
        logit_alpha = sigmoid_start + (sigmoid_end - sigmoid_start) * (t_steps ** sigmoid_power)
        alpha = logit_alpha.sigmoid()
    else:
        step_indices = torch.arange(num_steps + 1, dtype=torch.float64, device=latents.device)
        log_pi = (sigmoid_start + (sigmoid_end - sigmoid_start) * (torch.tensor(1, dtype=torch.float64, device=latents.device) ** sigmoid_power)).sigmoid().log() / (num_steps)
        alpha = (step_indices * log_pi).exp()
        alpha = torch.flip(alpha, [0])
        print(f'alpha:{alpha}')
        logit_alpha = alpha.logit()
        
    alpha_min = alpha_min if alpha_min is not None else alpha[0]

    if labels is not None:
        batch, label_dim = labels.shape
    else:
        batch = latents.shape[0]
        label_dim = 0

    # Initialize x_next based on the beta sampler.
    log_u = log_gamma((eta * alpha_min * latents).to(torch.float32)).to(torch.float64)
    log_v = log_gamma((eta - eta * alpha_min * latents).to(torch.float32)).to(torch.float64)
    x_next = (log_u - log_v).to(latents.device)

    ims = []
    im_xhats = []

    for i, (logit_alpha_cur, logit_alpha_next) in enumerate(zip(logit_alpha[:-1], logit_alpha[1:])):
        x_cur = x_next
        alpha_cur = logit_alpha_cur.sigmoid()
        alpha_next = logit_alpha_next.sigmoid()

        log_alpha_cur = logsigmoid(logit_alpha_cur)

        xmin = Shift
        xmax = Shift + Scale
        xmean = Shift + Scale / 2.0
        
        E1 = 1.0 / (eta * alpha_cur * Scale) * ((eta * alpha_cur * xmax).lgamma() - (eta * alpha_cur * xmin).lgamma())
        E2 = 1.0 / (eta * alpha_cur * Scale) * ((eta - eta * alpha_cur * xmin).lgamma() - (eta - eta * alpha_cur * xmax).lgamma())
        E_logit_x_t = E1 - E2

        V1 = 1.0 / (eta * alpha_cur * Scale) * ((eta * alpha_cur * xmax).digamma() - (eta * alpha_cur * xmin).digamma())
        V2 = 1.0 / (eta * alpha_cur * Scale) * ((eta - eta * alpha_cur * xmin).digamma() - (eta - eta * alpha_cur * xmax).digamma())

        grids = (torch.arange(0, 101, device=latents.device) / 100 + 0.5 / 100) * Scale + Shift
        grids = grids[:-1]
        alpha_x = alpha_cur * grids 
        grids = (torch.arange(0, 101, device=latents.device) / 100) * Scale + Shift
        alpha_x = alpha_cur * grids 
        V3 = ((eta * alpha_x).digamma() ** 2)
        V3[0] = (V3[0] + V3[-1]) / 2
        V3 = V3[:-1]
        V3 = (V3.mean() - E1 ** 2).clamp(0)   
        V4 = ((eta - eta * alpha_x).digamma() ** 2)
        V4[0] = (V4[0] + V4[-1]) / 2
        V4 = V4[:-1]
        V4 = (V4.mean() - E2 ** 2).clamp(0)
            
        std_logit_x_t = (V1 + V2 + V3 + V4).sqrt()
        logit_x_t = x_cur

        # logit_x0_hat = net((logit_x_t - E_logit_x_t) / std_logit_x_t, logit_alpha_cur).to(torch.float64)

        tmp_x = (logit_x_t - E_logit_x_t) / std_logit_x_t
        tmp_logit_alpha = logit_alpha_cur

        #----------Precond forward--------#

        tmp_x = tmp_x.to(torch.float32)
        tmp_logit_alpha = tmp_logit_alpha.to(torch.float32).reshape(-1, 1)
        # class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        labels = None if label_dim == 0 else labels.to(torch.float32).reshape(-1, label_dim)
        dtype = torch.float32
        c_skip = 1
        c_out = 1
        c_noise = -tmp_logit_alpha/8.0  #??

        x = tmp_x.to(dtype)
        t = c_noise

        if label_dim == 0:
            mask = None
        else:
            mask = (torch.rand(*labels.shape) > 0.2).int()
            mask = mask.to(x.device)

        

        
        # print(x.shape)
        # print(t.shape)


        #----------Pred-----------#

        F_x = net(x, t, labels, mask)
        assert F_x.dtype == dtype
        F_x = F_x.to(x.device)
        D_x = x + F_x.to(torch.float32)


        #----------BackLoss---------#

        logit_x0_hat = D_x

        x0_hat = torch.sigmoid(logit_x0_hat) * Scale + Shift

        alpha_reverse = (eta * alpha_next - eta * alpha_cur) * x0_hat
        beta_reverse = eta - eta * alpha_next * x0_hat
        log_u = log_gamma(alpha_reverse.to(torch.float32)).to(torch.float64)
        log_v = log_gamma(beta_reverse.to(torch.float32)).to(torch.float64)
        # print(f'x_cur:{x_cur.unsqueeze(-1).shape}')
        # print(f'log_u:{log_u.shape}')
        concatenated = torch.cat((x_cur.unsqueeze(-1), (log_u - log_v).unsqueeze(-1), (x_cur + log_u - log_v).unsqueeze(-1)), dim=3)
        x_next = torch.logsumexp(concatenated, dim=3)    

    out = (x0_hat - Shift) / Scale
    out1 = ((torch.sigmoid(x_next) / alpha_next - Shift) / Scale)
    return (out - 0.5) / 0.5, (out1 - 0.5) / 0.5    

def log_gamma(alpha):
    return torch.log(torch._standard_gamma(alpha))

#----------------------------------------------------------------------------
# EDM sampler (Algorithm 2).

def edm_sampler(
    net, latents, class_labels=None, randn_like=torch.randn_like,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
):
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    x_next = latents.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = net.round_sigma(t_cur + gamma * t_cur)
        x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * randn_like(x_cur)
        denoised = net(x_hat, t_hat, class_labels).to(torch.float64)
        d_cur = (x_hat - denoised) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur
        if i < num_steps - 1:
            denoised = net(x_next, t_next, class_labels).to(torch.float64)
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next

#----------------------------------------------------------------------------
# Generalized ablation sampler.

def ablation_sampler(
    net, latents, class_labels=None, randn_like=torch.randn_like,
    num_steps=18, sigma_min=None, sigma_max=None, rho=7,
    solver='heun', discretization='edm', schedule='linear', scaling='none',
    epsilon_s=1e-3, C_1=0.001, C_2=0.008, M=1000, alpha=1,
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
):
    assert solver in ['euler', 'heun']
    assert discretization in ['vp', 've', 'iddpm', 'edm']
    assert schedule in ['vp', 've', 'linear']
    assert scaling in ['vp', 'none']

    vp_sigma = lambda beta_d, beta_min: lambda t: (np.e ** (0.5 * beta_d * (t ** 2) + beta_min * t) - 1) ** 0.5
    vp_sigma_deriv = lambda beta_d, beta_min: lambda t: 0.5 * (beta_min + beta_d * t) * (sigma(t) + 1 / sigma(t))
    vp_sigma_inv = lambda beta_d, beta_min: lambda sigma: ((beta_min ** 2 + 2 * beta_d * (sigma ** 2 + 1).log()).sqrt() - beta_min) / beta_d
    ve_sigma = lambda t: t.sqrt()
    ve_sigma_deriv = lambda t: 0.5 / t.sqrt()
    ve_sigma_inv = lambda sigma: sigma ** 2

    if sigma_min is None:
        vp_def = vp_sigma(beta_d=19.9, beta_min=0.1)(t=epsilon_s)
        sigma_min = {'vp': vp_def, 've': 0.02, 'iddpm': 0.002, 'edm': 0.002}[discretization]
    if sigma_max is None:
        vp_def = vp_sigma(beta_d=19.9, beta_min=0.1)(t=1)
        sigma_max = {'vp': vp_def, 've': 100, 'iddpm': 81, 'edm': 80}[discretization]

    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)

    vp_beta_d = 2 * (np.log(sigma_min ** 2 + 1) / epsilon_s - np.log(sigma_max ** 2 + 1)) / (epsilon_s - 1)
    vp_beta_min = np.log(sigma_max ** 2 + 1) - 0.5 * vp_beta_d

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    if discretization == 'vp':
        orig_t_steps = 1 + step_indices / (num_steps - 1) * (epsilon_s - 1)
        sigma_steps = vp_sigma(vp_beta_d, vp_beta_min)(orig_t_steps)
    elif discretization == 've':
        orig_t_steps = (sigma_max ** 2) * ((sigma_min ** 2 / sigma_max ** 2) ** (step_indices / (num_steps - 1)))
        sigma_steps = ve_sigma(orig_t_steps)
    elif discretization == 'iddpm':
        u = torch.zeros(M + 1, dtype=torch.float64, device=latents.device)
        alpha_bar = lambda j: (0.5 * np.pi * j / M / (C_2 + 1)).sin() ** 2
        for j in torch.arange(M, 0, -1, device=latents.device):
            u[j - 1] = ((u[j] ** 2 + 1) / (alpha_bar(j - 1) / alpha_bar(j)).clip(min=C_1) - 1).sqrt()
        u_filtered = u[torch.logical_and(u >= sigma_min, u <= sigma_max)]
        sigma_steps = u_filtered[((len(u_filtered) - 1) / (num_steps - 1) * step_indices).round().to(torch.int64)]
    else:
        assert discretization == 'edm'
        sigma_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho

    if schedule == 'vp':
        sigma = vp_sigma(vp_beta_d, vp_beta_min)
        sigma_deriv = vp_sigma_deriv(vp_beta_d, vp_beta_min)
        sigma_inv = vp_sigma_inv(vp_beta_d, vp_beta_min)
    elif schedule == 've':
        sigma = ve_sigma
        sigma_deriv = ve_sigma_deriv
        sigma_inv = ve_sigma_inv
    else:
        assert schedule == 'linear'
        sigma = lambda t: t
        sigma_deriv = lambda t: 1
        sigma_inv = lambda sigma: sigma

    if scaling == 'vp':
        s = lambda t: 1 / (1 + sigma(t) ** 2).sqrt()
        s_deriv = lambda t: -sigma(t) * sigma_deriv(t) * (s(t) ** 3)
    else:
        assert scaling == 'none'
        s = lambda t: 1
        s_deriv = lambda t: 0

    t_steps = sigma_inv(net.round_sigma(sigma_steps))
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])
    t_next = t_steps[0]
    x_next = latents.to(torch.float64) * (sigma(t_next) * s(t_next))
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= sigma(t_cur) <= S_max else 0
        t_hat = sigma_inv(net.round_sigma(sigma(t_cur) + gamma * sigma(t_cur)))
        x_hat = s(t_hat) / s(t_cur) * x_cur + (sigma(t_hat) ** 2 - sigma(t_cur) ** 2).clip(min=0).sqrt() * s(t_hat) * S_noise * randn_like(x_cur)
        h = t_next - t_hat
        denoised = net(x_hat / s(t_hat), sigma(t_hat), class_labels).to(torch.float64)
        d_cur = (sigma_deriv(t_hat) / sigma(t_hat) + s_deriv(t_hat) / s(t_hat)) * x_hat - sigma_deriv(t_hat) * s(t_hat) / sigma(t_hat) * denoised
        x_prime = x_hat + alpha * h * d_cur
        t_prime = t_hat + alpha * h
        if solver == 'euler' or i == num_steps - 1:
            x_next = x_hat + h * d_cur
        else:
            assert solver == 'heun'
            denoised = net(x_prime / s(t_prime), sigma(t_prime), class_labels).to(torch.float64)
            d_prime = (sigma_deriv(t_prime) / sigma(t_prime) + s_deriv(t_prime) / s(t_prime)) * x_prime - sigma_deriv(t_prime) * s(t_prime) / sigma(t_prime) * denoised
            x_next = x_hat + h * ((1 - 1 / (2 * alpha)) * d_cur + 1 / (2 * alpha) * d_prime)
    return x_next

#----------------------------------------------------------------------------
# Wrapper for torch.Generator that allows specifying a different random seed
# for each sample in a minibatch.
class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

    def randn_like(self, input):
        return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])

#----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.
def parse_int_list(s):
    if isinstance(s, list): 
        return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges

#----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Evaluate diffusion-based generative model')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        opts = dnnlib.EasyDict(json.load(f))

    # Initialize distributed environment
    dist.init()
    
    # Parse seeds
    seeds = parse_int_list(opts.seeds)
    num_batches = ((len(seeds) - 1) // (opts.max_batch_size * dist.get_world_size()) + 1) * dist.get_world_size()
    all_batches = torch.as_tensor(seeds).tensor_split(num_batches)
    rank_batches = all_batches[dist.get_rank() :: dist.get_world_size()]

    if dist.get_rank() != 0:
        torch.distributed.barrier()

    dist.print0(f'Loading network from "{opts.network}"...')
    with dnnlib.util.open_url(opts.network, verbose=(dist.get_rank() == 0)) as f:
        net = pickle.load(f)['ema'].to(torch.device('cuda'))

    if dist.get_rank() == 0:
        torch.distributed.barrier()

    dist.print0(f'Generating {len(seeds)} samples to "{opts.outdir}"...')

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
    print(f'Sampler parameters: eta={eta}, sigmoid_start={sigmoid_start}, sigmoid_end={sigmoid_end}, sigmoid_power={sigmoid_power}, Scale={Scale}, Shift={Shift}, num_steps={opts.num_steps}')

    # 确保输出目录存在
    os.makedirs(opts.outdir, exist_ok=True)

    # 当前批次固定使用 batch_size=1
    batch_size = 1

    if opts.task == 'Hopper':
        dataset = HopperDataset(
            data_path = opts.data,
            horizon = opts.horizon
        )
        observation_dim = dataset.observation_dim
        action_dim = dataset.action_dim
        state_normalizer = dataset.state_normalizer
        action_normalizer = dataset.action_normalizer
        # condition_normalizer = dataset.condition_normalizer

        if condition:
            attr_dim = dataset.attr_dim
            attr = dataset.attr_normalized
        else:
            attr_dim = None
            attr = None

        env = HopperEnv()
    
        epoch = 0
        while epoch < 10:
            best_reward = 0
            best_survives = 0

            # start = dataset.original_states[epoch, 0]
            # start_action = dataset.original_actions[epoch, 0]
            # env.reset_to(start)

            start = env.reset()

            # datamean = dataset.get_stats['x_mean']
            datamean = torch.tensor(opts.datamean)

            rnd = StackedRandomGenerator(torch.device('cuda'), seeds)
            latents = (datamean * Scale + Shift).expand(batch_size, opts.horizon, observation_dim + action_dim).to(torch.device('cuda'))
            # latents = (datamean * Scale + Shift).expand(batch_size, opts.horizon, action_dim).to(torch.device('cuda'))


            if condition:
                #s0 = condition_normalizer.normalize(torch.tensor(start))
                # conditions = torch.rand(batch_size, observation_dim).to(torch.device('cuda'))
                
                # for range
                s0 = state_normalizer.normalize(torch.tensor(start))

                """                 
                bound_min = 1.4800
                bound_max = 1.4970
                bound_raw = torch.tensor([bound_min, bound_min, bound_max, bound_max],
                             dtype=attr.dtype, device=attr.device)
                # print(f'braw:{bound_raw.shape}')
                # bound_raw = bound_raw.expand(attr.shape[0], -1)  # [4]

                padding = torch.zeros((12 - 4), dtype=attr.dtype, device=attr.device)
                bound_full = torch.cat([bound_raw, padding], dim=0)  # [12]
                # print(f'bf:{bound_full.shape}')
                # print(bound_full[0])

                # 使用 state_normalizer 进行归一化
                bound_normalized = state_normalizer.normalize(bound_full)  # [B, 12]
                bound_slice = bound_normalized[:4]
                # print(bound_slice)
                
                cond_aug = torch.cat([s0, bound_slice], dim=0)  # [B, cond_dim + 4] """

                # print(f'cond_aug:{cond_aug.shape}')

                conditions = torch.rand(batch_size, observation_dim).to(torch.device('cuda'))

                conditions[:, :] = s0
                # print(conditions[0])
                # latents[:, 0, :observation_dim] = s0  # only action
            else:
                s0 = None
                conditions = None


            saved_count = 0
            while saved_count < 25:
                start_time = time.time()
                samples, samples1 = bd_sampler(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
                end_time = time.time()  
                print(f"[BD Sampler] Sampling time: {end_time - start_time:.4f} seconds")

                sequence = samples.clone().cpu()
                sequence1 = samples1.clone().cpu()
                un_s = state_normalizer.unnormalize(sequence[:, :, :observation_dim])
                un_a = action_normalizer.unnormalize(sequence[:, :, observation_dim:])
                

                sampled_traj = un_s
                actions = un_a
                # actions = action_normalizer.unnormalize(sequence)  # only actions
                # actions = action_normalizer.unnormalize(sequence1)  # only actions

                # actions[0, 0] = torch.tensor(start_action)  #!!!!

                od = os.path.join(opts.outdir, f"epoch-{epoch}")
                os.makedirs(od, exist_ok=True)
                save_path = os.path.join(od, f"traj_{saved_count+1:03d}.png")
                # 创建新的图形
                plt.figure(figsize=(10, 8))

                # sampled_traj, actions, reward, survival = A_loop(env, start, actions, opts.horizon, start)

                #dim1_values = sampled_traj[0, :, 1]
                #max_y = dim1_values.min()

                # print(max_y)

                # print(sampled_traj.shape)

                #print(f"Hopper gets reward of {reward[0]:.2f} and survives {survival[0]*100:.0f}%")
                #T = int(survival[0]*(opts.horizon-1))
                # env.plot_traj(sampled_traj[0, :T+1], title='Hopper', save_path=save_path)

                reward, survival, open_loop_traj = open_loop(env, start, actions[0])
                print(f"Hopper gets reward of {reward:.2f} and survives {survival*100:.0f}%")
                env.traj_comparison(sampled_traj[0], "sampled", open_loop_traj, "open-loop", title='Hopper', save_path=save_path)
                
                if survival >= best_survives:
                    best_survives = survival
                if reward >= best_reward:
                    best_reward = reward

                # 关闭图形以释放内存
                plt.close()
                
                saved_count += 1
                # print(f"Saved trajectory {saved_count}/25")

            epoch += 1
            print(f'best_reward:{best_reward}; best_survives:{best_survives}')

    else:
        pass

    #################################For Quadcopter################################
    """         

    dataset = QuadcopterDataset(
        data_path="/root/autodl-tmp/DDAT/code/Quadcopter/datasets/Quadcopter_1000trajs_200steps.npz"
    )
    pos_dim = dataset.pos_dim
    quat_dim = dataset.quat_dim
    act_dim = dataset.action_dim

    cond_normalizer = dataset.cond_normalizer

    pos_normalizer = dataset.pos_normalizer
    quat_normalizer = dataset.quat_normalizer
    vel_normalizer = dataset.vel_normalizer
    ang_vel_normalizer = dataset.ang_vel_normalizer
    rotor_vel_normalizer = dataset.rotor_vel_normalizer

    action_normalizer = dataset.action_normalizer


    # obs_pos_normalizer = Normalizer(obs_pos)
    # obs_quat_normalizer = Normalizer(obs_quat)
    # act_normalizer = Normalizer(act)

    # nor_obs_pos = obs_pos_normalizer.normalize(obs_pos)
    # nor_obs_quat = obs_quat_normalizer.normalize(obs_quat)
    # nor_act = act_normalizer.normalize(act)

    # x = torch.cat([nor_obs_pos, nor_obs_quat, nor_act], dim=-1)
    # att = torch.cat([nor_obs_pos, nor_obs_quat], dim=-1)
    # attr = att[:,0,:]

    # loading quadcopter env
    env = QuadcopterEnv()
    start = env.reset()

    s0 = torch.tensor(start, device=torch.device('cuda'))
    # s_range = torch.tensor([-1.1, -1.1, 0.53, 0.53], device=torch.device('cuda'))
    # s_range = torch.tensor([-80, -80, 50, 50], device=torch.device('cuda')) # Zero-shot
    # s_range = torch.tensor([-70, -70, 48, 48], device=torch.device('cuda'))
    s_range = torch.tensor([-1.6, -1.6, 0.66, 0.66], device=torch.device('cuda'))
    # s_range = torch.tensor([-65, -65, 45, 45], device=torch.device('cuda'))

    # nor_s0 = s0.clone()  # 一定不能调用内存！！！
    nor_s0 = torch.zeros(17)
    nor_s0[:3] = pos_normalizer.normalize(s0[:3].cpu())
    nor_s0[3:7] = quat_normalizer.normalize(s0[3:7].cpu())
    nor_s0[7:10] = vel_normalizer.normalize(s0[7:10].cpu())
    nor_s0[10:13] = ang_vel_normalizer.normalize(s0[10:13].cpu())
    nor_s0[13:17] = rotor_vel_normalizer.normalize(s0[13:17].cpu())

    nor_cond = cond_normalizer.normalize(s_range.cpu())
    # nor_cond = nor_cond.to(torch.device('cuda'))
    nor_s0 = torch.cat([nor_s0, nor_cond], dim=-1)
    # nor_s0 = nor_s0.to(torch.device('cuda'))


    # s0 = torch.tensor(dataset.states[0, 0], device=torch.device('cuda'))
    # print(f"s0: {s0}")
    
    # nor_s0_pos = obs_pos_normalizer.normalize(s0[:pos_dim])
    # nor_s0_quat = obs_quat_normalizer.normalize(s0[pos_dim:])
    # nor_s0 = torch.cat([nor_s0_pos, nor_s0_quat], dim=-1)

    # datamean = torch.mean(status['state_mean'], dim=0)
    datamean = torch.tensor(opts.datamean)
    print(f"datamean: {datamean}")

    rnd = StackedRandomGenerator(torch.device('cuda'), seeds)

    latents = (datamean * Scale + Shift).expand(batch_size, 200, act_dim).to(torch.device('cuda'))
    # latents[:, 0, :17] = nor_s0[:17]  # 起点

    # conditions = torch.rand(batch_size, pos_dim+quat_dim+act_dim).to(torch.device('cuda'))
    # conditions[:, :] = nor_s0
    conditions = None

    # 创建保存目录
    save_dir = "output/quadcopter_traj/"
    os.makedirs(save_dir, exist_ok=True)
    
    # 循环采样直到保存25张图片
    saved_count = 0
    while saved_count < 25:
        samples, samples1 = bd_sampler(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)

        sequence = samples.clone()
        #un_s = obs_pos_normalizer.unnormalize(sequence[:, :, :pos_dim])
        #un_q = obs_quat_normalizer.unnormalize(sequence[:, :, pos_dim:pos_dim+quat_dim])
        #un_a = act_normalizer.unnormalize(sequence[:, :, pos_dim+quat_dim:])
        # un_all = normalizer.unnormalize(sequence)
        # un_all[:,:3] /= 100
        # un_all[:,7:10] /= 100
        #sampled_traj = torch.cat([un_s, un_q], dim=-1)
        #actions = un_a

        #un_pos = pos_normalizer.unnormalize(sequence[:, :, :3].cpu())
        #un_quat = quat_normalizer.unnormalize(sequence[:, :, 3:7].cpu())
        #un_vel = vel_normalizer.unnormalize(sequence[:, :, 7:10].cpu())
        #un_ang_vel = ang_vel_normalizer.unnormalize(sequence[:, :, 10:13].cpu())
        #un_rotor_vel = rotor_vel_normalizer.unnormalize(sequence[:, :, 13:17].cpu())
        un_act = action_normalizer.unnormalize(sequence[:, :, :].cpu())

        #un_all = torch.cat([un_pos, un_quat, un_vel, un_ang_vel, un_rotor_vel, un_act], dim=-1)

        # sampled_traj = un_all[:, :, :17]
        sampled_traj = dataset.original_states
        actions = sequence
        # actions = dataset.original_actions

        # 检查采样轨迹的y值范围
        #y_values = sampled_traj[0, :, 1].cpu()  # 获取所有时间步的y值
        #y_min = y_values.min()
        #y_max = y_values.max()
        
        # 检查是否在指定范围内
        #in_range = (y_min >= s_range[0]) and (y_max <= s_range[2])
        #print(f"采样轨迹y值范围: [{y_min:.3f}, {y_max:.3f}], 目标范围: [{s_range[0]:.3f}, {s_range[2]:.3f}]")
        #print(f"是否在范围内: {'是' if in_range else '否'}")

        # print(f'start: {start}')
        # print(f's0: {s0}')
        reward, survival, open_loop_traj = open_loop(env, start, actions[0])
        print(f"quadcopter gets reward of {reward:.2f} and survives {survival*100:.0f}%")
        
        # 如果survival大于50%，保存图片
        if 1:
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
            print(f"Saved trajectory {saved_count}/25")
        
        

    exit(0)


    """
    ###########################################################################

    #################################For PushT################################
    """     
    if 1:
        # conda deactivate && conda activate bd && bash evaluate.sh
        dataset = PushTDataset(
            data_path="/root/autodl-tmp/BetaDiffuser/datasets/datasets/data_pushT/pusht/pusht_cchi_v7_replay.zarr"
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

        obs_normalizer = Normalizer(x)           
        attr_normalizer = Normalizer(attr)  
        
        # loading pushT env
        env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
        start, info = env.reset()

        s0 = np.concatenate((start, start[:2]))
        print(f"s0: {s0}")

        s0 = torch.tensor(s0, device=torch.device('cuda'))

        # s0 = torch.tensor([ 331.86529218, 405.78162222, 315.78827883, 311.93291151, 0.98086858, 331.86529218, 405.78162222], device=torch.device('cuda'))
        # s0 = torch.tensor([267.32519144, 370.47253465, 352.41959677, 328.78944621, 1.43576038, 267.32519144, 370.47253465], device=torch.device('cuda'))
        nor_s0 = attr_normalizer.normalize(s0)

        datamean = torch.tensor(opts.datamean)

        trajectories = []
        frames = []

        for i in range(5):
            rnd = StackedRandomGenerator(torch.device('cuda'), seeds)

            latents = (datamean * Scale + Shift).expand(batch_size, 246, observation_dim + action_dim).to(torch.device('cuda'))
            latents[:, 0, :observation_dim+action_dim] = nor_s0  # 起点

            conditions = torch.rand(batch_size, observation_dim+action_dim).to(torch.device('cuda'))
            conditions[:, :] = nor_s0

            samples, samples1 = bd_sampler(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)

            sequence = samples.clone()
            x_un = obs_normalizer.unnormalize(sequence)
            x_un[:, 0, :] = s0

            actions = x_un[0, :16, observation_dim:].cpu()
            trajectories.append(actions)
            

            for k in range(len(actions)):
                print(f"actions: {actions[k]}")
                action = actions[k].numpy()  # 转换为numpy数组
                observation, reward, terminated, truncated, info = env.step(action)
                print(f"observation: {observation[:2]}")
                # 获取当前帧
                frame = env.render()
                # 将numpy数组转换为PIL图像
                img = Image.fromarray(frame)
                frames.append(img)

                tmp_s0 = np.concatenate((observation, observation[:2]))
                s0 = torch.tensor(tmp_s0, device=torch.device('cuda'))
                nor_s0 = attr_normalizer.normalize(s0)

        trajectories = torch.stack(trajectories)
        print(f"trajectories: {trajectories.shape}")
        save_dir = 'output/gifs'
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        gif_path = os.path.join(save_dir, f'trajectory_{timestamp}.gif')
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=100,  # 每帧显示时间(ms)
            loop=0  # 无限循环
        )
        print(f"轨迹已保存为: {gif_path}")
        env.close()
        exit(0)


    print("sample finish!")
    exit(0) 
    """

    ##########################################################################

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

    # 针对每个 batch_seeds 循环，记录日志并生成对应图片
    for iter_idx, batch_seeds in enumerate(tqdm.tqdm(rank_batches, unit='batch', disable=(dist.get_rank() != 0))):
        # 如果当前 batch 没有 seed 则跳过
        if len(batch_seeds) == 0:
            continue

        # 使用 StringIO 收集本次循环的所有 print 输出
        log_buffer = io.StringIO()
        with contextlib.redirect_stdout(log_buffer):
            torch.distributed.barrier()

            env = datasets.load_environment(opts.env)
            renderer = Maze2dRenderer(env=opts.env)

            # 重置起点：每次迭代都重新初始化
            s0 = env.reset()
            print(f's0: {s0}')
            nor_s0 = torch.tensor(dataset.normalizer.normalize(s0, 'observations'))

            # 重置终点：设置新的目标点
            env.set_target()
            target_xy = env._target
            print(f'target_xy: {target_xy}')
            target = np.array([*target_xy, 0., 0.])
            nor_target = torch.tensor(dataset.normalizer.normalize(target, 'observations'))

            # 准备 datamean
            datamean = torch.tensor(opts.datamean)
            print(f'datamean: {datamean}')

            rnd = StackedRandomGenerator(torch.device('cuda'), batch_seeds)

            latents = (datamean * Scale + Shift).expand(batch_size, opts.horizon, observation_dim + action_dim).to(torch.device('cuda'))
            print(f'latents.shape: {latents.shape}')

            # 重置采样起止位置
            latents[:, 0, :observation_dim] = nor_s0  # 起点
            latents[:, -1, :observation_dim] = nor_target  # 终点

            # 构造条件输入（将起点和终点都作为条件输入）
            conditions = torch.rand(batch_size, observation_dim * 2).to(torch.device('cuda'))  # 初始和终点都作为cond输入
            conditions[:, :] = torch.cat((nor_s0, nor_target), dim=-1)  # 初始位置作为attr输入
            print(f'cond_shape: {conditions.shape}')

            # 根据采样器类型选择采样器
            if sampler_type == 'dirichlet':
                # 使用Dirichlet采样器
                dist.print0('使用Dirichlet采样器生成样本')
                from dirichlet_sampler import sbd_sampler
                samples, samples1 = sbd_sampler(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)
            else:
                # 使用Beta采样器（默认）
                dist.print0('使用Beta采样器生成样本')
                # 根据是否存在 ablation 参数选择采样器
                sampler_kwargs = {key: value for key, value in sampler_kwargs.items() if value is not None}
                have_ablation_kwargs = any(x in sampler_kwargs for x in ['solver', 'discretization', 'schedule', 'scaling'])
                print(f'have_ablation_kwargs? {have_ablation_kwargs}')
                sampler_fn = ablation_sampler if have_ablation_kwargs else bd_sampler
                samples, samples1 = sampler_fn(net, latents, conditions, randn_like=rnd.randn_like, **sampler_kwargs)

            sequence = samples.cpu()
            un_s = dataset.normalizer.unnormalize(sequence[:, :, :observation_dim], 'observations')
            un_a = dataset.normalizer.unnormalize(sequence[:, :, observation_dim:], 'actions')
            x_un = torch.cat((un_s, un_a), dim=-1)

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
                print(f't: {t} | r: {reward:.2f} |  R: {total_reward:.2f} | score: {score:.4f} | {action}')
                xy = next_observation[:2]
                goal = env.unwrapped._target
                print(f'maze | pos: {xy} | goal: {goal}')

                rollout.append(next_observation.copy())
                if terminal:
                    break

            print(f'sample_action_max: {x_un[:, :, observation_dim:].max()}')
            print(f'sample_action_min: {x_un[:, :, observation_dim:].min()}')

            # 保存 rollout 图片，文件名包含 rank 和当前迭代号
            rollout_filename = os.path.join(opts.outdir, f"rollout_rank{dist.get_rank()}_iter{iter_idx}.png")
            renderer.composite(rollout_filename, np.array(rollout)[None], ncol=1)

            # 绘制并保存动作分布的直方图
            data = x_un[:, :, observation_dim:].cpu().numpy().flatten()
            plt.figure(figsize=(8, 6))
            plt.hist(data, bins=50, density=True, alpha=0.75, color='skyblue', edgecolor='black')
            plt.xlabel('Value')
            plt.ylabel('Density')
            plt.title('Tensor Value Distribution')
            plt.grid(True)
            hist_filename = os.path.join(opts.outdir, f"samples_action_distribution_rank{dist.get_rank()}_iter{iter_idx}.png")
            plt.savefig(hist_filename, dpi=300)
            plt.close()

        # 将本次迭代的 log 内容写入对应的 log 文件
        log_filename = os.path.join(opts.outdir, f"log_rank{dist.get_rank()}_iter{iter_idx}.txt")
        with open(log_filename, "w") as log_file:
            log_file.write(log_buffer.getvalue())

    torch.distributed.barrier()
    dist.print0('Done.')

if __name__ == "__main__":
    main()