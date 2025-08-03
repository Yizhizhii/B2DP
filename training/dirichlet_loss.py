import torch
import torch.nn.functional as F
import numpy as np
from torch_utils import persistence
from torch.nn.functional import logsigmoid
from typing import Dict, List, Optional, Union, Tuple
from torch_utils import distributed as dist

from training.stick_breaking import (
    stick_break, 
    inverse_stick_break, 
    normalize_simplex, 
    scale_simplex,
    log_gamma, 
    kl_gamma, 
    kl_dirichlet
)

# 常量定义
MIN = torch.finfo(torch.float32).tiny
EPS = torch.finfo(torch.float32).eps

@persistence.persistent_class
class StickBreakingDirichletLoss:
    """
    Stick-Breaking Dirichlet扩散的损失函数
    使用两个独立的Beta扩散过程，通过stick-breaking转换生成Dirichlet分布
    """
    def __init__(self, 
                 eta: float = None,
                 sigmoid_start: float = None, 
                 sigmoid_end: float = None, 
                 sigmoid_power: float = None,
                 Scale: float = None, 
                 Shift: float = None, 
                 constraint_dims: List[int] = None,
                 constraint_sum: float = 1.0,
                 T: int = 200, 
                 epsilon_t: float = 1e-5,
                 lossType: str = 'KLUB'):
        """
        初始化Stick-Breaking Dirichlet扩散损失函数
        
        Args:
            eta: Beta分布参数，控制扩散过程的方差
            sigmoid_start: Sigmoid噪声时间表的起始值
            sigmoid_end: Sigmoid噪声时间表的结束值
            sigmoid_power: Sigmoid噪声时间表的幂参数
            Scale: 缩放因子
            Shift: 偏移因子
            constraint_dims: 需要进行约束的维度索引列表（用于stick-breaking变换）
            constraint_sum: 约束维度的和（默认为1.0）
            T: 扩散过程的时间步数
            epsilon_t: 最小时间步长
            lossType: 损失类型，可选'KLUB', 'KLUB_marginal', 'KLUB_conditional', 'L2', 'L1'等
        """
        self.eta = eta
        self.sigmoid_start = sigmoid_start
        self.sigmoid_end = sigmoid_end
        self.sigmoid_power = sigmoid_power
        self.Scale = Scale
        self.Shift = Shift
        self.constraint_dims = constraint_dims
        self.constraint_sum = constraint_sum
        self.T = T
        self.lossType = lossType
        self.epsilon_t = epsilon_t
        self.min = MIN
        self.eps = EPS
        self.min_clamp = MIN

    def __call__(self, net1, net2, trajs, labels=None, augment_pipe=None):
        """
        计算Stick-Breaking Dirichlet扩散的损失
        
        Args:
            net: 神经网络模型，可以是单个模型或包含两个模型的字典
                如果使用两个模型，net应该是一个字典，包含'constrained'和'regular'两个键
            trajs: 形状为 [batch_size, horizon, dim] 的轨迹数据
            labels: 可选的标签
            augment_pipe: 可选的数据增强管道
            
        Returns:
            torch.Tensor: 计算得到的损失值
        """
        batch_size, horizon, dim = trajs.shape
        
        if labels is not None:
            batch, label_dim = labels.shape
        else:
            label_dim = 0

        # 随机采样位置
        rnd_uniform = torch.rand([batch_size, 1, 1], device=trajs.device)
        rnd_position = 1 + rnd_uniform * (self.epsilon_t - 1)  # 保证rnd_position在(ε,1)之间

        # 计算logit_alpha及其上一时刻版本
        logit_alpha = self.sigmoid_start + (self.sigmoid_end - self.sigmoid_start) * (rnd_position ** self.sigmoid_power)
        rnd_position_previous = rnd_position * 0.95
        logit_alpha_previous = self.sigmoid_start + (self.sigmoid_end - self.sigmoid_start) * (rnd_position_previous ** self.sigmoid_power)

        # 通过sigmoid得到alpha，确保数值在(0,1)
        alpha = logit_alpha.sigmoid()       # [batch_size, 1, 1]
        alpha_previous = logit_alpha_previous.sigmoid()  # [batch_size, 1, 1]
        delta = (alpha_previous - alpha).to(torch.float32)

        eta = torch.ones_like(alpha) * self.eta  # [batch_size, 1, 1]

        # 处理输入数据x0，支持数据增强管道
        if augment_pipe is not None:
            x0, augment_labels = augment_pipe(trajs)
        else:
            x0, augment_labels = trajs, None

        # 将 x0 调整到指定区间，防止数值异常
        x0 = (((x0 + 1.0) / 2.0).clamp(0, 1)) * self.Scale + self.Shift


        # 约束维度的处理
        constrained_dims = x0[:, :, self.constraint_dims]
        
        # 确保有足够的维度进行stick-breaking转换
        if constrained_dims.shape[-1] < 3:
            dist.print0(f"警告: 约束维度数量({constrained_dims.shape[-1]})不足，至少需要3个维度进行stick-breaking转换")
            # 补充维度至3维
            pad_dims = 3 - constrained_dims.shape[-1]
            if pad_dims > 0:
                pad_values = torch.ones_like(constrained_dims[:, :, :1]) * 0.01
                constrained_dims = torch.cat([constrained_dims] + [pad_values] * pad_dims, dim=-1)
        
        # 归一化x1,x2,x3并应用缩放
        constrained_norm = normalize_simplex(constrained_dims)
        constrained_scaled = scale_simplex(constrained_norm, self.constraint_sum)
        
        # 将标准化后的值放回原始x0对应位置
        for i, dim in enumerate(self.constraint_dims):
            if i < constrained_scaled.shape[-1]:  # 确保索引不越界
                x0[:, :, dim] = constrained_scaled[:, :, i]
        


        v1, v2 = inverse_stick_break(constrained_norm)
        
 
        
        # 确保v1和v2是[batch_size, horizon, 3]的形状
        if v1.dim() != 3 or v2.dim() != 3:
            # 如果维度不正确，重新整形
            v1 = v1.reshape(batch_size, horizon, 3)
            v2 = v2.reshape(batch_size, horizon, 3)
            dist.print0(f"重塑后 v1 shape: {v1.shape}, v2 shape: {v2.shape}")
        
        # 对v1和v2应用Beta扩散
        # 使用专门的DiT处理约束维度

        constrained_net = net2
        v1_noisy, v1_hat = self._apply_beta_diffusion(v1, alpha, alpha_previous, eta, constrained_net, logit_alpha)
        v2_noisy, v2_hat = self._apply_beta_diffusion(v2, alpha, alpha_previous, eta, constrained_net, logit_alpha)

        
        # 重新应用stick-breaking转换
        y_hat = stick_break(v1_hat, v2_hat)
        y_hat_scaled = scale_simplex(y_hat, self.constraint_sum)
        
        # 计算约束维度的损失
        loss_constrained = self._compute_stick_breaking_loss(
            v1, v2, v1_hat, v2_hat, alpha, alpha_previous, eta, delta)
        
        # unconstrained
        unconstrained_dims = [i for i in range(dim) if i not in self.constraint_dims]
        x_unconstrained = x0[:, :, 3:]

        
        regular_net = net1
        loss_unconstrained = self._apply_regular_beta_diffusion(
        x_unconstrained, alpha, alpha_previous, eta, delta, regular_net, logit_alpha)
        
        # 组合损失
        loss1 = loss_unconstrained
        loss2 = loss_constrained
       
        
        # 检查损失中的NaN/Inf值
        if torch.isnan(loss1).any() or torch.isinf(loss1).any():
            loss1 = torch.tensor(0.0, device=loss1.device, requires_grad=True)
        if torch.isnan(loss2).any() or torch.isinf(loss2).any():
            loss2 = torch.tensor(0.0, device=loss2.device, requires_grad=True)
        
        return loss1, loss2

    def _apply_beta_diffusion(self, x, alpha, alpha_previous, eta, net, logit_alpha, labels=None):
        """
        对输入应用Beta扩散过程
        
        Args:
            x: 输入数据
            alpha: 当前时间步的alpha值
            alpha_previous: 上一时间步的alpha值
            eta: Beta分布参数
            net: 神经网络模型
            logit_alpha: 当前时间步的logit_alpha值
            labels: 可选标签
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (噪声化数据, 预测的去噪数据)
        """
        # 计算 log_gamma
        log_u = log_gamma((eta * alpha * x).to(torch.float32))
        log_v = log_gamma((eta - eta * alpha * x).to(torch.float32))
        logit_x_t = (log_u - log_v).to(x.device)

        xmin = self.Shift
        xmax = self.Shift + self.Scale

        # 计算期望和方差项
        denom = (eta * alpha * self.Scale).clamp(min=self.min_clamp)
        E1 = 1.0 / denom * (
            ((eta * alpha * xmax).clamp(min=self.min_clamp)).lgamma() -
            ((eta * alpha * xmin).clamp(min=self.min_clamp)).lgamma()
        )
        denom2 = (eta * alpha * self.Scale).clamp(min=self.min_clamp)
        E2 = 1.0 / denom2 * (
            ((eta - eta * alpha * xmin).clamp(min=self.min_clamp)).lgamma() -
            ((eta - eta * alpha * xmax).clamp(min=self.min_clamp)).lgamma()
        )
        E_logit_x_t = E1 - E2

        denom3 = (eta * alpha * self.Scale).clamp(min=self.min_clamp)
        V1 = 1.0 / denom3 * (
            ((eta * alpha * xmax).clamp(min=self.min_clamp)).digamma() -
            ((eta * alpha * xmin).clamp(min=self.min_clamp)).digamma()
        )
        denom4 = (eta * alpha * self.Scale).clamp(min=self.min_clamp)
        V2 = 1.0 / denom4 * (
            ((eta - eta * alpha * xmin).clamp(min=self.min_clamp)).digamma() -
            ((eta - eta * alpha * xmax).clamp(min=self.min_clamp)).digamma()
        )

        # 利用网格计算其他方差项
        grids = (torch.arange(0, 101, device=x.device, dtype=torch.float32) / 100) * self.Scale + self.Shift  # [101]
        alpha_x = alpha[:, :, 0] * grids.unsqueeze(0)  # [batch_size, 101]

        V3 = ((eta.squeeze(-1) * alpha_x).clamp(min=self.min_clamp).digamma() ** 2)
        V3[:, 0] = (V3[:, 0] + V3[:, -1]) / 2
        V3 = V3[:, :-1]
        V3 = (V3.mean(dim=1).unsqueeze(1).unsqueeze(2) - E1 ** 2).clamp(min=0)

        V4 = (((eta.squeeze(-1) - eta.squeeze(-1) * alpha_x).clamp(min=self.min_clamp)).digamma() ** 2)
        V4[:, 0] = (V4[:, 0] + V4[:, -1]) / 2
        V4 = V4[:, :-1]
        V4 = (V4.mean(dim=1).unsqueeze(1).unsqueeze(2) - E2 ** 2).clamp(min=0)

        # 修改std_logit_x_t的计算，确保维度为[batch_size, 1, 1]
        std_logit_x_t = (V1 + V2 + V3 + V4).clamp(min=1e-6).sqrt()  # [batch_size, 1, 1]

        # 预处理输入
        

        
        tmp_x = (logit_x_t - E_logit_x_t) / std_logit_x_t
        tmp_logit_alpha = logit_alpha

        # 神经网络前向传播
        x_hat = self._network_forward(tmp_x, tmp_logit_alpha, net, labels)
        
        return logit_x_t, x_hat

    def _network_forward(self, x, t, net, labels=None):
        """
        执行神经网络的前向传播
        
        Args:
            x: 输入数据
            t: 时间步
            net: 神经网络模型
            labels: 可选标签
            
        Returns:
            torch.Tensor: 网络输出
        """
        # 预处理
        x = x.to(torch.float32)
        t = t.to(torch.float32).reshape(-1, 1)
        
        if labels is not None:
            label_dim = labels.shape[1]
            labels_proc = labels.to(torch.float32).reshape(-1, label_dim)
            # 可选的标签掩码，用于条件训练
            mask = (torch.rand(*labels_proc.shape, device=labels_proc.device) > 0.2).int()
        else:
            labels_proc = None
            mask = None
        
        # 网络前向传播

        F_x = net(x, t, labels_proc, mask)
        F_x = F_x.to(x.device)
        D_x = x + F_x.to(torch.float32)
        
        # 应用sigmoid激活
        logit_x0_hat = D_x
        x0_hat = torch.sigmoid(logit_x0_hat) * self.Scale + self.Shift
        
        return x0_hat

    def _apply_regular_beta_diffusion(self, x, alpha, alpha_previous, eta, delta, net, logit_alpha, labels=None):
        """
        应用常规Beta扩散到非约束维度
        
        Args:
            x: 输入数据
            alpha: 当前时间步的alpha值
            alpha_previous: 上一时间步的alpha值
            eta: Beta分布参数
            delta: alpha变化量
            net: 神经网络模型
            logit_alpha: 当前时间步的logit_alpha值
            labels: 可选标签
            
        Returns:
            torch.Tensor: 损失值
        """
        # 应用Beta扩散
        _, x_hat = self._apply_beta_diffusion(x, alpha, alpha_previous, eta, net, logit_alpha, labels)
        
        # 计算损失
        alpha_p = eta * delta * x
        beta_p = eta - eta * alpha_previous * x
        alpha_q = eta * delta * x_hat
        beta_q = eta - eta * alpha_previous * x_hat

        _alpha_p = eta * alpha * x
        _beta_p = eta - eta * alpha * x
        _alpha_q = eta * alpha * x_hat
        _beta_q = eta - eta * alpha * x_hat

        # 计算各种KLUB损失
        KLUB_conditional = (kl_gamma(alpha_q, alpha_p).clamp(0) +
                           kl_gamma(beta_q, beta_p).clamp(0) -
                           kl_gamma(alpha_q + beta_q, alpha_p + beta_p).clamp(0)).clamp(0)
        
        KLUB_marginal = (kl_gamma(_alpha_q, _alpha_p).clamp(0) +
                        kl_gamma(_beta_q, _beta_p).clamp(0) -
                        kl_gamma(_alpha_q + _beta_q, _alpha_p + _beta_p).clamp(0)).clamp(0)
        
        KLUB_conditional_AS = (kl_gamma(alpha_p, alpha_q).clamp(0) +
                              kl_gamma(beta_p, beta_q).clamp(0) -
                              kl_gamma(alpha_p + beta_p, alpha_q + beta_q).clamp(0)).clamp(0)
        
        KLUB_marginal_AS = (kl_gamma(_alpha_p, _alpha_q).clamp(0) +
                           kl_gamma(_beta_p, _beta_q).clamp(0) -
                           kl_gamma(_alpha_p + _beta_p, _alpha_q + _beta_q).clamp(0)).clamp(0)
        
        # 选择损失类型
        loss_dict = {
            'KLUB': (.99 * KLUB_conditional + .01 * KLUB_marginal),
            'KLUB_marginal': KLUB_marginal,
            'KLUB_conditional': KLUB_conditional,
            'KLUB_AS': (0.99 * KLUB_conditional_AS + 0.01 * KLUB_marginal_AS),
            'ELBO': 0.99 * KLUB_conditional_AS + 0.01 * KLUB_marginal_AS,
            'KLUB_marginal_AS': KLUB_marginal_AS,
            'SNR_Weighted_ELBO': KLUB_marginal_AS,
            'KLUB_conditional_AS': KLUB_conditional_AS,
            'L2': torch.square(x - x_hat),
            'L1': torch.abs(x - x_hat),
        }
        
        if self.lossType not in loss_dict:
            raise NotImplementedError(f"损失类型 {self.lossType} 未实现")
            
        return loss_dict[self.lossType]

    def _compute_stick_breaking_loss(self, v1, v2, v1_hat, v2_hat, alpha, alpha_previous, eta, delta):
        """
        计算stick-breaking转换中v1和v2的损失
        
        Args:
            v1: 真实的v1
            v2: 真实的v2
            v1_hat: 预测的v1
            v2_hat: 预测的v2
            alpha: 当前时间步的alpha值
            alpha_previous: 上一时间步的alpha值
            eta: Beta分布参数
            delta: alpha变化量
            
        Returns:
            torch.Tensor: v1和v2的组合损失
        """
        # 计算v1的损失
        alpha_p_v1 = eta * delta * v1
        beta_p_v1 = eta - eta * alpha_previous * v1
        alpha_q_v1 = eta * delta * v1_hat
        beta_q_v1 = eta - eta * alpha_previous * v1_hat

        _alpha_p_v1 = eta * alpha * v1
        _beta_p_v1 = eta - eta * alpha * v1
        _alpha_q_v1 = eta * alpha * v1_hat
        _beta_q_v1 = eta - eta * alpha * v1_hat

        # 计算v2的损失
        alpha_p_v2 = eta * delta * v2
        beta_p_v2 = eta - eta * alpha_previous * v2
        alpha_q_v2 = eta * delta * v2_hat
        beta_q_v2 = eta - eta * alpha_previous * v2_hat

        _alpha_p_v2 = eta * alpha * v2
        _beta_p_v2 = eta - eta * alpha * v2
        _alpha_q_v2 = eta * alpha * v2_hat
        _beta_q_v2 = eta - eta * alpha * v2_hat
        
        # 组合KLUB损失
        KLUB_conditional_v1 = (kl_gamma(alpha_q_v1, alpha_p_v1).clamp(0) +
                              kl_gamma(beta_q_v1, beta_p_v1).clamp(0) -
                              kl_gamma(alpha_q_v1 + beta_q_v1, alpha_p_v1 + beta_p_v1).clamp(0)).clamp(0)
        
        KLUB_marginal_v1 = (kl_gamma(_alpha_q_v1, _alpha_p_v1).clamp(0) +
                           kl_gamma(_beta_q_v1, _beta_p_v1).clamp(0) -
                           kl_gamma(_alpha_q_v1 + _beta_q_v1, _alpha_p_v1 + _beta_p_v1).clamp(0)).clamp(0)
        
        KLUB_conditional_v2 = (kl_gamma(alpha_q_v2, alpha_p_v2).clamp(0) +
                              kl_gamma(beta_q_v2, beta_p_v2).clamp(0) -
                              kl_gamma(alpha_q_v2 + beta_q_v2, alpha_p_v2 + beta_p_v2).clamp(0)).clamp(0)
        
        KLUB_marginal_v2 = (kl_gamma(_alpha_q_v2, _alpha_p_v2).clamp(0) +
                           kl_gamma(_beta_q_v2, _beta_p_v2).clamp(0) -
                           kl_gamma(_alpha_q_v2 + _beta_q_v2, _alpha_p_v2 + _beta_p_v2).clamp(0)).clamp(0)
        
        # 直接L2/L1损失
        L2_v1 = torch.square(v1 - v1_hat)
        L2_v2 = torch.square(v2 - v2_hat)
        L1_v1 = torch.abs(v1 - v1_hat)
        L1_v2 = torch.abs(v2 - v2_hat)
        
        # 损失字典
        loss_dict = {
            'KLUB': (.99 * (KLUB_conditional_v1 + KLUB_conditional_v2) + 
                    .01 * (KLUB_marginal_v1 + KLUB_marginal_v2)),
            'KLUB_marginal': KLUB_marginal_v1 + KLUB_marginal_v2,
            'KLUB_conditional': KLUB_conditional_v1 + KLUB_conditional_v2,
            'L2': L2_v1 + L2_v2,
            'L1': L1_v1 + L1_v2,
        }
        
        if self.lossType not in loss_dict:
            raise NotImplementedError(f"损失类型 {self.lossType} 未实现")
            
        return loss_dict[self.lossType] 