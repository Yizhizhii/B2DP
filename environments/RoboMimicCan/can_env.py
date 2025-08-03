import numpy as np
import robosuite as rs
from robosuite.wrappers.gym_wrapper import GymWrapper

class CanEnv:
    """
    RoboMimic Can环境类，用于Diffusion模型
    
    观察空间：53维，包含机器人状态和物体位置信息
    
    动作空间：7维，包含以下内容：
    - 前6维：连续动作（机器人末端执行器的位置和旋转）
    - 最后1维：离散动作（抓取器开合，值为-1或1）
    """
    
    def __init__(self, render=False):
        """初始化RoboMimic Can环境"""
        self.name = "RoboMimicCan"
        self.render_mode = render
        
        # 创建robosuite环境
        self.env = GymWrapper(
            rs.make(
                env_name="PickPlaceCan",                # 任务名：与数据集保持一致
                robots="Panda",               # 使用Panda机器人
                has_renderer=True,            # 渲染到屏幕
                has_offscreen_renderer=True,  # 添加离屏渲染支持
                use_camera_obs=False,         # 让摄像机图像进 obs / render
                camera_names=["frontview"],   # 选一台相机
            ) 
        )
        print("成功加载robosuite环境")
        
        # 设置状态和动作空间的维度
        self.state_size = 57  # 观察维度
        # self.action_size = 7  # 动作维度（6连续+1离散）
        self.action_size = 8  # 动作维度（6连续+2离散）

        # 模型中使用的维度
        self.observation_dim = self.state_size
        self.action_dim = 8  # 连续动作(6个)加上离散动作one-hot编码(2个)
        
        # 组合状态和动作维度
        self.sa_dim = self.state_size + self.action_dim
        
        # 动作范围限制
        self.action_max = np.ones(self.action_size)
        self.action_min = -self.action_max
        
        # 示例状态范围（可以根据数据集统计调整）
        self.state_min = -10.0 * np.ones(self.state_size)
        self.state_max = 10.0 * np.ones(self.state_size)

        self.low_bound = -10.0 * np.ones(self.state_size)
        self.high_bound = 10.0 * np.ones(self.state_size)
        
        # 任务描述
        self.description = "RoboMimic机器人抓取易拉罐任务"
        
        # 为了兼容，设置时间步长
        self.dt = 0.02  # 机器人控制频率通常为50Hz
        
        print(f"已创建RoboMimicCan环境，观察维度: {self.observation_dim}, 动作维度: {self.action_dim}")
    
    def reset(self):
        """重置环境并返回初始状态"""
        self.episode_step = 0
        obs, _ = self.env.reset()
        return obs

    def reset_to_state(self, state):
        """重置环境到指定状态"""
        self.env.reset_to(state)
    
    def step(self, action):
        """执行动作并返回下一个状态"""
        assert isinstance(action, np.ndarray), f"action必须是numpy数组，而不是{type(action)}"
        
        self.episode_step += 1
        obs, reward, done, truncated, info = self.env.step(action)
        return obs, reward, done, truncated, info
    
    def random_policy(self, state):
        """随机策略，用于生成随机动作"""
        return self.env.action_space.sample()
    
    def render(self):
        """渲染环境"""
        return self.env.render()
    
    def close(self):
        """关闭环境"""
        self.env.close() 