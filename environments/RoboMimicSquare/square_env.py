import numpy as np
import robosuite as rs
from robosuite.wrappers.gym_wrapper import GymWrapper

class SquareEnv:
    """
    RoboMimic Square环境类，用于Diffusion模型
    
    观察空间：57维，包含机器人状态和物体位置信息
    
    动作空间：7维，包含以下内容：
    - 前6维：连续动作（机器人末端执行器的位置和旋转）
    - 最后1维：离散动作（抓取器开合，值为-1或1）
    """
    
    def __init__(self, render=False):
        """初始化RoboMimic Square环境"""
        self.name = "RoboMimicSquare"
        self.render_mode = render
        
        # 创建robosuite环境
        try:
            self.env = GymWrapper(
                rs.make(
                    env_name="NutAssemblySquare",        # 任务名：与数据集保持一致
                    robots="Panda",                    # 使用Panda机器人
                    has_renderer=render,               # 渲染到屏幕
                    has_offscreen_renderer=True,       # 添加离屏渲染支持
                    use_camera_obs=False,              # 让摄像机图像进 obs / render
                    camera_names=["frontview"],        # 选一台相机
                )
            )
            print("成功加载robosuite环境")
            self._use_robosuite = True
        except Exception as e:
            print(f"警告: 无法加载robosuite环境: {e}")
            print("使用伪环境代替")
            self._use_robosuite = False
        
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
        
        # 为了与RoboMimic投影兼容，设置状态的各部分索引
        self.observed_vel_indices = np.arange(0, 3)    # 速度相关指标
        self.observed_pos_indices = np.arange(3, 10)   # 位置相关指标
        self.observed_rot_indices = np.arange(10, 57)  # 旋转相关指标
        
        # 任务描述
        self.description = "RoboMimic机器人抓取方块任务"
        
        # 为了兼容，设置时间步长
        self.dt = 0.02  # 机器人控制频率通常为50Hz
        
        print(f"已创建RoboMimicSquare环境，观察维度: {self.observation_dim}, 动作维度: {self.action_dim}")
        
        # 环境状态
        self.state = np.zeros(self.state_size)
    
    def reset(self):
        """重置环境并返回初始状态"""
        self.episode_step = 0
        if self._use_robosuite:
            obs, _ = self.env.reset()
            self.state = obs
            return obs
        else:
            # 伪环境的重置
            self.state = np.random.randn(self.state_size)
            return self.state

    def reset_to_state(self, state):
        """重置环境到指定状态"""
        if self._use_robosuite:
            self.env.reset_to(state)
        else:
            # 伪环境中直接设置状态
            self.state = state.copy()
    
    def step(self, action):
        """执行动作并返回下一个状态"""
        assert isinstance(action, np.ndarray), f"action必须是numpy数组，而不是{type(action)}"
        
        self.episode_step += 1
        if self._use_robosuite:
            obs, reward, done, truncated, info = self.env.step(action)
            self.state = obs
            return obs, reward, done, truncated, info
        else:
            # 伪环境的步进
            self.state = np.random.randn(self.state_size)  # 随机状态，仅用于演示
            return self.state, 0.0, False, False, {}
    
    def random_policy(self, state):
        """随机策略，用于生成随机动作"""
        if self._use_robosuite:
            return self.env.action_space.sample()
        else:
            return np.random.uniform(self.action_min, self.action_max)
    
    def render(self):
        """渲染环境"""
        if self._use_robosuite:
            return self.env.render()
        else:
            pass  # 伪环境不渲染
    
    def close(self):
        """关闭环境"""
        if self._use_robosuite:
            self.env.close()
    
    def get_stif(self, state, noPos=True, noRot=True):
        """获取参考投影矩阵
        
        与RoboMimic任务兼容的特殊函数
        """
        stif = np.eye(self.state_size)  # 默认是单位矩阵
        
        # 根据参数选择性地移除位置和旋转相关的约束
        if noPos:
            stif[self.observed_pos_indices, self.observed_pos_indices] = 0
        if noRot:
            stif[self.observed_rot_indices, self.observed_rot_indices] = 0
        
        return stif 