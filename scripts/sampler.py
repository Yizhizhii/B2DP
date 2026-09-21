import re
import torch
import numpy as np
from torch.nn.functional import logsigmoid

#----------------------------------------------------------------------------
MIN = torch.finfo(torch.float32).tiny
EPS = torch.finfo(torch.float32).eps

#----------------------------------------------------------------------------
# Beta 扩散采样器

def beta_sample(
    net, latents, labels=None, randn_like=torch.randn_like,
    num_steps=None, alpha_min=None, eta=None, sigmoid_start=None, sigmoid_end=None, sigmoid_power=None, start_step=None, Scale=None, Shift=None, condition_mask=None
):
    """
    使用Beta扩散模型生成样本
    
    Args:
        net: 预训练的扩散网络模型
        latents: 初始潜变量
        labels: 条件标签
        randn_like: 随机生成函数
        num_steps: 采样步数
        alpha_min: 最小alpha值
        eta: Beta分布参数
        sigmoid_start: Sigmoid开始参数
        sigmoid_end: Sigmoid结束参数
        sigmoid_power: Sigmoid指数参数
        start_step: 开始步数
        Scale: 缩放参数
        Shift: 平移参数
    
    Returns:
        生成的样本和相关统计数据
    """
    #t_dim = 0
    #t_h = 1
    #mem_v = []
    #mem_v2 = []

    #first_v = latents[:, t_h, t_dim]  #[B, 1, 1]
    #sec_v = latents[:, t_h, 10]  #[B, 1, 1]

    #print(f'fv:{first_v}')

    #mem_v.append(first_v)
    #mem_v2.append(sec_v)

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

    if labels is not None:
        batch, label_dim = labels.shape
    else:
        batch = latents.shape[0]
        label_dim = 0

    if condition_mask is not None:
        if labels is None:
            raise ValueError("condition_mask requires labels")
        if condition_mask.shape != labels.shape:
            raise ValueError("condition_mask must have the same shape as labels")
        condition_mask = condition_mask.to(latents.device, dtype=torch.int)

    # 使用Beta采样器初始化x_next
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

        tmp_x = (logit_x_t - E_logit_x_t) / std_logit_x_t
        tmp_logit_alpha = logit_alpha_cur

        #----------Precond forward--------#

        tmp_x = tmp_x.to(torch.float32)
        tmp_logit_alpha = tmp_logit_alpha.to(torch.float32).reshape(-1, 1)
        labels = None if label_dim == 0 else labels.to(torch.float32).reshape(-1, label_dim)
        dtype = torch.float32
        c_skip = 1
        c_out = 1
        c_noise = -tmp_logit_alpha/8.0

        x = tmp_x.to(dtype)
        t = c_noise

        if label_dim == 0:
            mask = None
        elif condition_mask is None:
            mask = (torch.rand(*labels.shape) > 0.2).int().to(x.device)
        else:
            mask = condition_mask

        #----------Pred-----------#
        F_x = net(x, t, labels, mask)
        assert F_x.dtype == dtype
        F_x = F_x.to(x.device)
        D_x = x + F_x.to(torch.float32)

        #----------BackLoss---------#
        logit_x0_hat = D_x

        x0_hat = torch.sigmoid(logit_x0_hat) * Scale + Shift

        t_o =  (x0_hat - Shift) / Scale
        cur_v = (t_o - 0.5) / 0.5
        #mem_v.append(cur_v[:, t_h, t_dim])
        #mem_v2.append(cur_v[:, t_h, 10])

        alpha_reverse = (eta * alpha_next - eta * alpha_cur) * x0_hat
        beta_reverse = eta - eta * alpha_next * x0_hat
        log_u = log_gamma(alpha_reverse.to(torch.float32)).to(torch.float64)
        log_v = log_gamma(beta_reverse.to(torch.float32)).to(torch.float64)
        concatenated = torch.cat((x_cur.unsqueeze(-1), (log_u - log_v).unsqueeze(-1), (x_cur + log_u - log_v).unsqueeze(-1)), dim=3)
        x_next = torch.logsumexp(concatenated, dim=3)    

    #actual_v = torch.stack(mem_v, dim=-1)
    #actual_v2 = torch.stack(mem_v2, dim=-1)
    
    if num_steps == 0:
        return latents, latents   
    else:
        out = (x0_hat - Shift) / Scale
        out1 = ((torch.sigmoid(x_next) / alpha_next - Shift) / Scale)
        return (out - 0.5) / 0.5, (out1 - 0.5) / 0.5

def log_gamma(alpha):
    """计算gamma函数的对数值"""
    return torch.log(torch._standard_gamma(alpha))

# Dirichlet 扩散采样器
def sbd_sampler(
    net, latents, labels=None, randn_like=torch.randn_like,
    num_steps=None, sigma_min=None, sigma_max=None, 
    scaling=None, S_churn=0, S_min=0, S_max=float('inf'), S_noise=1, 
    start_step=None, Scale=None, Shift=None, **kwargs
):
    """
    Stick-Breaking Dirichlet采样器 (根据需要使用)
    """
    # 简单占位，如需详细实现可根据原代码添加
    return None, None

#----------------------------------------------------------------------------
# 工具函数：为 minibatch 中的每个样本指定不同的随机种子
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
# 解析逗号分隔的数字或范围列表，返回整数列表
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

def slow_randomize_segment(v: np.ndarray, segment_length: int = 10) -> np.ndarray:
    """
    对前 segment_length 步做随机但平滑插值：
    - 保留 v[0]，v[segment_length] 原始值
    - 在两者之间生成升序随机因子
    - 插值填充前 segment_length+1 个点
    """
    seg_end = min(segment_length, len(v) - 1)
    start_val = v[0]
    end_val = v[seg_end]
    # 生成升序随机因子，使得变化更随机且缓慢
    factors = np.sort(np.random.rand(seg_end + 1))
    
    v_new = v.copy()
    v_new[:seg_end + 1] = start_val + (end_val - start_val) * factors
    return v_new

def scale_curves_to_target(curves, target, last_n=5):
    """
    将每条曲线最后 last_n 步的均值，映射到 target：
      factor = target / mean(curve[-last_n:])
      返回 curve * factor
    """
    scaled = []
    for v in curves:
        final_mean = np.mean(v[-last_n:])
        factor = target / final_mean if final_mean != 0 else 1.0
        scaled.append(np.concatenate([v[:80], v[80:] * factor]))
    return scaled 