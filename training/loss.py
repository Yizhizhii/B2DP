import torch
import numpy as np

EPS=torch.finfo(torch.float32).eps
MIN=torch.finfo(torch.float32).tiny

from torch_utils import persistence

from torch.nn.functional import logsigmoid

#----------------------------------------------------------------------------
# Loss function corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPLoss:
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma(1 + rnd_uniform * (self.epsilon_t - 1))
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

#----------------------------------------------------------------------------
# Loss function corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VELoss:
    def __init__(self, sigma_min=0.02, sigma_max=100):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** rnd_uniform)
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------
# Improved loss function proposed in the paper "Elucidating the Design Space
# of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss



#---------------------------------------------------------------------------#
class BetaDiffLoss:
    def __init__(self, eta=None, sigmoid_start=None, sigmoid_end=None, sigmoid_power=None,
                 Scale=None, Shift=None, T=200, epsilon_t=1e-5, lossType='KLUB'):
        self.eta = eta
        self.sigmoid_start = sigmoid_start
        self.sigmoid_end = sigmoid_end
        self.sigmoid_power = sigmoid_power
        self.Scale = Scale
        self.Shift = Shift
        self.T = T
        self.lossType = lossType
        self.epsilon_t = epsilon_t
        self.min = torch.finfo(torch.float32).tiny
        self.eps = torch.finfo(torch.float32).eps
        self.min_clamp = MIN

    def __call__(self, net, trajs, labels=None, augment_pipe=None):
        batch_size, horizon, dim = trajs.shape  # 例如：[16, 100, 15]
        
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

        # 计算 log_gamma，注意对输入做clamp处理
        log_u = self.log_gamma((eta * alpha * x0).to(torch.float32))
        log_v = self.log_gamma((eta - eta * alpha * x0).to(torch.float32))
        logit_x_t = (log_u - log_v).to(trajs.device)

        xmin = self.Shift
        xmax = self.Shift + self.Scale

        # 计算期望和方差项时，对分母进行clamp以防除以极小值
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
        grids = (torch.arange(0, 101, device=trajs.device, dtype=torch.float32) / 100) * self.Scale + self.Shift  # [101]
        alpha_x = alpha[:, :, 0] * grids.unsqueeze(0)  # [batch_size, 101]

        V3 = ((eta.squeeze(-1) * alpha_x).clamp(min=self.min_clamp).digamma() ** 2)
        V3[:, 0] = (V3[:, 0] + V3[:, -1]) / 2
        V3 = V3[:, :-1]
        V3 = (V3.mean(dim=1).unsqueeze(1).unsqueeze(2) - E1 ** 2).clamp(min=0)

        V4 = (((eta.squeeze(-1) - eta.squeeze(-1) * alpha_x).clamp(min=self.min_clamp)).digamma() ** 2)
        V4[:, 0] = (V4[:, 0] + V4[:, -1]) / 2
        V4 = V4[:, :-1]
        V4 = (V4.mean(dim=1).unsqueeze(1).unsqueeze(2) - E2 ** 2).clamp(min=0)

        std_logit_x_t = (V1 + V2 + V3 + V4).clamp(min=1e-6).sqrt()  # 避免sqrt(0或负数)

        tmp_x = (logit_x_t - E_logit_x_t) / std_logit_x_t
        tmp_logit_alpha = logit_alpha

        # ----------Preconditioned Forward----------
        tmp_x = tmp_x.to(torch.float32)
        tmp_logit_alpha = tmp_logit_alpha.to(torch.float32).reshape(-1, 1)
        
        if label_dim == 0:
            labels_proc = None
        else:
            labels_proc = labels.to(torch.float32).reshape(-1, label_dim)
        
        dtype = torch.float32
        c_skip = 1
        c_out = 1
        c_noise = -tmp_logit_alpha / 8.0  # 可根据需要调整
        
        if label_dim == 0:
            mask = None
        else:
            mask = (torch.rand(*labels_proc.shape, device=labels_proc.device) > 0.2).int()

        x = tmp_x.to(dtype)
        t = c_noise

        # ----------预测----------
        F_x = net(x, t, labels_proc, mask)
        assert F_x.dtype == dtype
        F_x = F_x.to(x.device)
        D_x = x + F_x.to(torch.float32)

        # ----------反向Loss计算----------
        logit_x0_hat = D_x
        x0_hat = torch.sigmoid(logit_x0_hat) * self.Scale + self.Shift

        alpha = alpha.clamp(min=1e-4, max=1.0)
        alpha_previous = alpha_previous.clamp(min=1e-4, max=1.0)
        x0 = x0.clamp(min=0.0, max=1.0)
        delta = delta.clamp(min=1e-4)  # 避免 delta 为 0 造成后续 alpha_p 为 0


        loss = self.compute_loss(x0, x0_hat, alpha, alpha_previous, eta, delta, logit_x_t)
        
        # 如果loss中存在NaN/Inf，打印调试信息并返回0
        if torch.isnan(loss).any() or torch.isinf(loss).any():
                      
            print("NaN or Inf detected in loss!")
            print("alpha.min():", alpha.min().item())
            print("x0.min():", x0.min().item(), "x0.max():", x0.max().item())
            print("delta.min():", delta.min().item())
            print("lossType:", self.lossType) 
            
            loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
        
        return loss

    def compute_loss(self, x0, x0_hat, alpha, alpha_previous, eta, delta,logit_x_t):
        alpha_p = eta*delta*x0 
        beta_p = eta-eta*alpha_previous*x0
        alpha_q = eta*delta*x0_hat
        beta_q  = eta-eta*alpha_previous*x0_hat 

        _alpha_p = eta*alpha*x0 
        _beta_p  = eta-eta*alpha*x0
        _alpha_q = eta*alpha*x0_hat
        _beta_q  = eta-eta*alpha*x0_hat 

        KLUB_conditional = (self.KL_gamma(alpha_q,alpha_p).clamp(0)\
                                + self.KL_gamma(beta_q,beta_p).clamp(0)\
                                - self.KL_gamma(alpha_q+beta_q,alpha_p+beta_p).clamp(0)).clamp(0)
        KLUB_marginal = (self.KL_gamma(_alpha_q,_alpha_p).clamp(0)\
                            + self.KL_gamma(_beta_q,_beta_p).clamp(0)\
                            - self.KL_gamma(_alpha_q+_beta_q,_alpha_p+_beta_p).clamp(0)).clamp(0)

        
        KLUB_conditional_AS = (self.KL_gamma(alpha_p,alpha_q).clamp(0)\
                                    + self.KL_gamma(beta_p,beta_q).clamp(0)\
                                    - self.KL_gamma(alpha_p+beta_p,alpha_q+beta_q).clamp(0)).clamp(0)
        KLUB_marginal_AS = (self.KL_gamma(_alpha_p,_alpha_q).clamp(0)\
                                + self.KL_gamma(_beta_p,_beta_q).clamp(0)\
                                - self.KL_gamma(_alpha_p+_beta_p,_alpha_q+_beta_q).clamp(0)).clamp(0)
        #loss = KLUB_marginal
        loss_dict = {
            'KLUB': (.99 * KLUB_conditional + .01 * KLUB_marginal),
            'KLUB_marginal': KLUB_marginal,
            'KLUB_conditional': KLUB_conditional,
            'KLUB_AS': (0.99 * KLUB_conditional_AS + 0.01 * KLUB_marginal_AS),
            'ELBO': 0.99 * KLUB_conditional_AS + 0.01 * KLUB_marginal_AS,
            'KLUB_marginal_AS': KLUB_marginal_AS,
            'SNR_Weighted_ELBO': KLUB_marginal_AS,
            'KLUB_conditional_AS': KLUB_conditional_AS,
            'L2': torch.square(x0 - x0_hat),
            'L1': torch.abs(x0 - x0_hat),
            # Add other loss types here
        }

        #print(loss_dict)

        if self.lossType not in loss_dict:
            raise NotImplementedError("Loss type not implemented")
        loss = loss_dict[self.lossType]
        
        return loss_dict[self.lossType]
        #return loss
    
    #Define Beta-diffusion functions
    def log_gamma(self, alpha):
        #return torch.log(torch._standard_gamma(alpha).clamp(MIN))
        gamma = torch.distributions.Gamma(alpha.clamp(min=1e-4), torch.ones_like(alpha))
        sample = gamma.rsample()
        return torch.log(sample.clamp(min=self.min_clamp))

        # return torch.log(torch._standard_gamma(alpha.to(torch.float32)).clamp(MIN))
        #return torch.log(torch._standard_gamma(alpha.to(torch.float64))).to(torch.float32)



    def KL_gamma(self, alpha_p, alpha_q, beta_p=None, beta_q=None):
        """
        Calculates the KL divergence between two Gamma distributions.
        alpha_p: the shape of the first Gamma distribution Gamma(alpha_p,beta_p).
        alpha_q: the shape of the second Gamma distribution Gamma(alpha_q,beta_q).
        beta_p (optional): the rate (inverse scale) of the first Gamma distribution Gamma(alpha_p,beta_p).
        beta_q (optional): the rate (inverse scale) of the second Gamma distribution Gamma(alpha_q,beta_q).
        """    
        min_val = 1e-4
        alpha_p = alpha_p.clamp(min=min_val)
        alpha_q = alpha_q.clamp(min=min_val)

        KL = (alpha_p - alpha_q) * torch.digamma(alpha_p) - torch.lgamma(alpha_p) + torch.lgamma(alpha_q)
        if beta_p is not None and beta_q is not None:
            beta_p = beta_p.clamp(min=min_val)
            beta_q = beta_q.clamp(min=min_val)
            KL = KL + alpha_q * (torch.log(beta_p) - torch.log(beta_q)) + alpha_p * (beta_q / beta_p - 1.0)
        return KL

    def KL_beta(self, alpha_p,beta_p,alpha_q,beta_q):
        """
        Calculates the KL divergence between two Beta distributions
        KL(Beta(alpha_p,beta_p) || Beta(alpha_q,beta_q))
        """
        KL =KL_gamma(alpha_p,alpha_q)+KL_gamma(beta_p,beta_q)-KL_gamma(alpha_p+beta_p,alpha_q+beta_q)
        return KL
