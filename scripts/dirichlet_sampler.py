import torch
import numpy as np
from torch.distributions import Beta
from typing import Dict, List, Optional, Union, Tuple

from training.stick_breaking import (
    stick_break, 
    normalize_simplex,
    scale_simplex,
    log_gamma
)

# 常量定义
MIN = torch.finfo(torch.float32).tiny
EPS = torch.finfo(torch.float32).eps

def sbd_sampler(
    net, 
    latents, 
    labels=None, 
    randn_like=torch.randn_like,
    num_steps=None, 
    alpha_min=None, 
    eta=None, 
    sigmoid_start=None, 
    sigmoid_end=None, 
    sigmoid_power=None, 
    start_step=None, 
    Scale=None, 
    Shift=None,
    constraint_dims=None,
    constraint_sum=1.0
):
    """
    Stick-Breaking Dirichlet扩散采样器
    
    Args:
        net: 神经网络模型
        latents: 输入随机噪声，形状为 [batch_size, horizon, dim]
        labels: 可选标签
        randn_like: 生成随机噪声的函数
        num_steps: 采样步数
        alpha_min: 最小alpha值
        eta: Beta分布参数
        sigmoid_start: Sigmoid噪声时间表的起始值
        sigmoid_end: Sigmoid噪声时间表的结束值
        sigmoid_power: Sigmoid噪声时间表的幂参数
        start_step: 起始步骤
        Scale: 缩放因子
        Shift: 偏移因子
        constraint_dims: 需要约束的维度索引列表
        constraint_sum: 约束维度的和（默认为1.0）
        
    Returns:
        torch.Tensor: 采样结果
    """
    # 设置时间步骤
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
        logit_alpha = alpha.logit()
    
    alpha_min = alpha_min if alpha_min is not None else alpha[0]
    
    batch_size, horizon, dim = latents.shape
    if labels is not None:
        batch, label_dim = labels.shape
    
    # 初始化潜变量
    # 对于约束维度，我们使用stick-breaking变换
    if constraint_dims is not None and len(constraint_dims) > 0:
        # 从Beta(1,1)初始化v1和v2
        v1_init = torch.rand_like(latents[:, :, constraint_dims[0]])
        v2_init = torch.rand_like(latents[:, :, constraint_dims[1]])
        
        # 计算stick-breaking结果
        y_init = stick_break(v1_init, v2_init)
        y_init_scaled = scale_simplex(y_init, constraint_sum)
        
        # 将约束结果放入原始latents
        for i, dim in enumerate(constraint_dims):
            latents[:, :, dim] = y_init_scaled[:, :, i].to(torch.float64)
    
    # 使用Beta扩散初始化所有维度
    log_u = log_gamma((eta * alpha_min * latents).to(torch.float32)).to(torch.float64)
    log_v = log_gamma((eta - eta * alpha_min * latents).to(torch.float32)).to(torch.float64)
    x_next = (log_u - log_v).to(latents.device)
    
    # 主采样循环
    for i, (logit_alpha_cur, logit_alpha_next) in enumerate(zip(logit_alpha[:-1], logit_alpha[1:])):
        x_cur = x_next
        alpha_cur = logit_alpha_cur.sigmoid()
        alpha_next = logit_alpha_next.sigmoid()
        
        # 计算E[logit(x_t)]和Var[logit(x_t)]
        xmin = Shift
        xmax = Shift + Scale
        
        # 计算E_logit_x_t
        E1 = 1.0 / (eta * alpha_cur * Scale) * (
            (eta * alpha_cur * xmax).lgamma() - 
            (eta * alpha_cur * xmin).lgamma()
        )
        E2 = 1.0 / (eta * alpha_cur * Scale) * (
            (eta - eta * alpha_cur * xmin).lgamma() - 
            (eta - eta * alpha_cur * xmax).lgamma()
        )
        E_logit_x_t = E1 - E2
        
        # 计算方差项
        V1 = 1.0 / (eta * alpha_cur * Scale) * (
            (eta * alpha_cur * xmax).digamma() - 
            (eta * alpha_cur * xmin).digamma()
        )
        V2 = 1.0 / (eta * alpha_cur * Scale) * (
            (eta - eta * alpha_cur * xmin).digamma() - 
            (eta - eta * alpha_cur * xmax).digamma()
        )
        
        # 更多方差项计算
        grids = (torch.arange(0, 101, device=latents.device) / 100) * Scale + Shift
        alpha_x = alpha_cur * grids
        V3 = ((eta * alpha_x).digamma()) ** 2
        V3[0] = (V3[0] + V3[-1]) / 2
        V3 = V3[:-1]
        V3 = (V3.mean() - E1 ** 2).clamp(0)
        
        V4 = ((eta - eta * alpha_x).digamma()) ** 2
        V4[0] = (V4[0] + V4[-1]) / 2
        V4 = V4[:-1]
        V4 = (V4.mean() - E2 ** 2).clamp(0)
        
        std_logit_x_t = (V1 + V2 + V3 + V4).sqrt()
        logit_x_t = x_cur
        
        # 准备网络输入
        tmp_x = (logit_x_t - E_logit_x_t) / std_logit_x_t
        tmp_logit_alpha = logit_alpha_cur
        
        # 神经网络前向传播
        tmp_x = tmp_x.to(torch.float32)
        tmp_logit_alpha = tmp_logit_alpha.to(torch.float32).reshape(-1, 1)
        
        if labels is not None:
            labels_proc = labels.to(torch.float32).reshape(-1, label_dim)
        else:
            labels_proc = None
            
        # 进行预测
        F_x = net(tmp_x, tmp_logit_alpha, labels_proc)
        logit_x0_hat = (tmp_x + F_x.to(torch.float32)).to(torch.float64)
        x0_hat = torch.sigmoid(logit_x0_hat) * Scale + Shift
        
        # 对约束维度进行特殊处理
        if constraint_dims is not None and len(constraint_dims) > 0:
            # 提取约束维度的预测结果
            constrained_x0_hat = x0_hat[:, :, constraint_dims]
            
            # 归一化约束维度的预测结果
            constrained_norm = normalize_simplex(constrained_x0_hat)
            constrained_scaled = scale_simplex(constrained_norm, constraint_sum)
            
            # 将归一化结果放回原始x0_hat
            for i, dim in enumerate(constraint_dims):
                x0_hat[:, :, dim] = constrained_scaled[:, :, i]
        
        # 计算reverse过程参数
        alpha_reverse = (eta * alpha_next - eta * alpha_cur) * x0_hat
        beta_reverse = eta - eta * alpha_next * x0_hat
        
        # 计算log gamma
        log_u = log_gamma(alpha_reverse.to(torch.float32)).to(torch.float64)
        log_v = log_gamma(beta_reverse.to(torch.float32)).to(torch.float64)
        
        # Stick-Breaking更新规则
        concatenated = torch.cat(
            (x_cur.unsqueeze(-1), (log_u - log_v).unsqueeze(-1), (x_cur + log_u - log_v).unsqueeze(-1)), 
            dim=-1
        )
        x_next = torch.logsumexp(concatenated, dim=-1)
    
    # 最终处理结果
    out = (x0_hat - Shift) / Scale
    out1 = ((torch.sigmoid(x_next) / alpha_next - Shift) / Scale)
    
    # 对约束维度进行最终处理
    if constraint_dims is not None and len(constraint_dims) > 0:
        # 提取约束维度的最终结果
        constrained_out = out[:, :, constraint_dims]
        constrained_out1 = out1[:, :, constraint_dims]
        
        # 归一化约束维度的最终结果
        constrained_norm_out = normalize_simplex(constrained_out)
        constrained_scaled_out = scale_simplex(constrained_norm_out, constraint_sum)
        
        constrained_norm_out1 = normalize_simplex(constrained_out1)
        constrained_scaled_out1 = scale_simplex(constrained_norm_out1, constraint_sum)
        
        # 将归一化结果放回原始输出
        for i, dim in enumerate(constraint_dims):
            out[:, :, dim] = constrained_scaled_out[:, :, i]
            out1[:, :, dim] = constrained_scaled_out1[:, :, i]
    
    # 返回结果（调整到范围[-1, 1]）
    return (out - 0.5) / 0.5, (out1 - 0.5) / 0.5 