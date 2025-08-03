import torch
import torch.nn.functional as F
import numpy as np
from torch.distributions import Beta
from typing import List, Tuple, Optional, Union

# 常量定义
MIN = torch.finfo(torch.float32).tiny
EPS = torch.finfo(torch.float32).eps

def stick_break(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """
    实现stick-breaking变换，将两个Beta随机变量转换为三维单纯形
    
    Args:
        v1: 第一个Beta变量，形状为 (...) 
        v2: 第二个Beta变量，形状为 (...)
    
    Returns:
        torch.Tensor: 形状为 (..., 3) 的stick-breaking结果，满足y1 + y2 + y3 = 1
    """

    
    # 计算stick-breaking结果
    y1 = v1
    y2 = (1 - v1) * v2
    y3 = (1 - v1) * (1 - v2)


    # 将结果沿着新的维度堆叠
    result = torch.stack([y1, y2, y3], dim=-1)

    # 验证结果的和为1
    sum_check = result.sum(dim=-1)
    if not torch.allclose(sum_check, torch.ones_like(sum_check), rtol=1e-5, atol=1e-5):
        # 如果和不为1，进行归一化
        result = normalize_simplex(result)
    
    return result

def inverse_stick_break(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    实现stick-breaking的逆变换，将三维单纯形转换为两个Beta随机变量
    
    Args:
        y: 形状为 (..., 3) 的stick-breaking结果，满足y[..., 0] + y[..., 1] + y[..., 2] = 1
        
    Returns:
        tuple: (v1, v2) 两个Beta变量，保持与y相同的前缀维度，并添加一个维度3
    """
    # 确保输入是在最后一个维度上的3个值
    if y.shape[-1] != 3:
        raise ValueError(f"inverse_stick_break期望最后一个维度大小为3，实际大小为{y.shape[-1]}")
    
    # 提取每个分量，保持原始维度
    y1 = y[..., 0]
    y2 = y[..., 1]
    y3 = y[..., 2]
    
    # 计算v1和v2，保持原始维度
    v1 = y1
    v2 = y2 / (1 - y1 + EPS)  # 防止除零
    
    # 确保v1和v2保持与输入相同的前缀维度，并添加一个维度3
    # 如果输入是[batch_size, horizon, 3]，则v1和v2应该是[batch_size, horizon, 3]
    # 如果输入是[batch_size, 3]，则v1和v2应该是[batch_size, 3]
    
    # 扩展v1和v2到3维
    v1_expanded = torch.stack([v1, v1, v1], dim=-1)
    v2_expanded = torch.stack([v2, v2, v2], dim=-1)
    
    return v1_expanded, v2_expanded

def normalize_simplex(y: torch.Tensor) -> torch.Tensor:
    """
    将输入归一化为单纯形（所有元素和为1）
    
    Args:
        y: 形状为 (..., n) 的张量
        
    Returns:
        torch.Tensor: 归一化后的张量，满足y.sum(dim=-1) = 1
    """
    return y / (y.sum(dim=-1, keepdim=True) + EPS)

def scale_simplex(y: torch.Tensor, c: float) -> torch.Tensor:
    """
    将单纯形按照常数c缩放
    
    Args:
        y: 形状为 (..., n) 的单纯形张量，满足y.sum(dim=-1) = 1
        c: 缩放常数
        
    Returns:
        torch.Tensor: 缩放后的张量，满足y.sum(dim=-1) = c
    """
    return y * c

def log_gamma(alpha: torch.Tensor) -> torch.Tensor:
    """
    计算log(Gamma(alpha))，处理数值稳定性
    
    Args:
        alpha: 输入张量
        
    Returns:
        torch.Tensor: log(Gamma(alpha))的结果
    """
    return torch.log(torch._standard_gamma(alpha.to(torch.float32)).clamp(MIN))

def kl_gamma(alpha_p: torch.Tensor, alpha_q: torch.Tensor, 
            beta_p: Optional[torch.Tensor] = None, 
            beta_q: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    计算两个Gamma分布之间的KL散度
    
    Args:
        alpha_p: 第一个Gamma分布的shape参数
        alpha_q: 第二个Gamma分布的shape参数
        beta_p: 第一个Gamma分布的scale参数（可选）
        beta_q: 第二个Gamma分布的scale参数（可选）
        
    Returns:
        torch.Tensor: KL散度
    """
    KL = (alpha_p - alpha_q) * torch.digamma(alpha_p) - torch.lgamma(alpha_p) + torch.lgamma(alpha_q)
    if beta_p is not None and beta_q is not None:
        KL = KL + alpha_q * (torch.log(beta_p) - torch.log(beta_q)) + alpha_p * (beta_q / beta_p - 1.0)
    return KL

def kl_dirichlet(alpha_p: torch.Tensor, alpha_q: torch.Tensor) -> torch.Tensor:
    """
    计算两个Dirichlet分布之间的KL散度
    
    Args:
        alpha_p: 第一个Dirichlet分布的参数，形状为 (..., n)
        alpha_q: 第二个Dirichlet分布的参数，形状为 (..., n)
        
    Returns:
        torch.Tensor: KL散度
    """
    sum_p = alpha_p.sum(dim=-1)
    sum_q = alpha_q.sum(dim=-1)
    
    term1 = torch.lgamma(sum_p) - torch.lgamma(sum_q)
    term2 = torch.sum(torch.lgamma(alpha_q) - torch.lgamma(alpha_p), dim=-1)
    term3 = torch.sum((alpha_p - alpha_q) * (torch.digamma(alpha_p) - torch.digamma(sum_p.unsqueeze(-1))), dim=-1)
    
    return term1 + term2 + term3

def convert_simplex_to_dirichlet_params(y: torch.Tensor, concentration: float = 1.0) -> torch.Tensor:
    """
    将单纯形转换为狄利克雷分布参数
    
    Args:
        y: 形状为 (..., n) 的单纯形张量，满足y.sum(dim=-1) = 1
        concentration: 浓度参数
        
    Returns:
        torch.Tensor: 形状为 (..., n) 的狄利克雷分布参数
    """
    return y * concentration

def collect_constraint_dims(dims: List[int], total_dims: int) -> Tuple[List[int], List[int]]:
    """
    将维度分为约束维度和非约束维度
    
    Args:
        dims: 约束维度的索引列表
        total_dims: 总维度数
        
    Returns:
        Tuple[List[int], List[int]]: (约束维度列表, 非约束维度列表)
    """
    all_dims = set(range(total_dims))
    constraint_dims = set(dims)
    unconstrained_dims = list(all_dims - constraint_dims)
    return list(constraint_dims), unconstrained_dims 