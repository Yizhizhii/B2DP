import torch
from torch.utils.data import Dataset
import numpy as np
import os
from training.utils import Normalizer

class QuadcopterDataset(Dataset):
    """
    This environment describes a fully nonlinear quadcopter

    ## Action Space
    | Num | Action                 | Min | Max | Name | Unit |
    | --- | ---------------------- | --- | --- | ---- | ---- |
    | 0   | Torque on first rotor  | -1  |  1  | w0d  |  N   |
    | 1   | Torque on second rotor | -1  |  1  | w1d  |  N   |
    | 2   | Torque on third rotor  | -1  |  1  | w2d  |  N   |
    | 3   | Torque on fourth rotor | -1  |  1  | w3d  |  N   |

    ## Observation Space
    | Num | Observation                            | Min  | Max | Name | Unit  |
    | --- | -------------------------------------- | ---- | --- | ---- | ----- |
    | 0   | x-coordinate of the center of mass     | -Inf | Inf |  x   |  cm   |
    | 1   | y-coordinate of the center of mass     | -Inf | Inf |  y   |  cm   |
    | 2   | z-coordinate of the center of mass     | -Inf | Inf |  z   |  cm   |
    | 3   | w-orientaiont of the body (quaternion) | -Inf | Inf |  q0  |  rad  |
    | 4   | x-orientaiont of the body (quaternion) | -Inf | Inf |  q1  |  rad  |
    | 5   | y-orientaiont of the body (quaternion) | -Inf | Inf |  q2  |  rad  |
    | 6   | z-orientaiont of the body (quaternion) | -Inf | Inf |  q3  |  rad  |
    
    | 7   | x-velocity of the center of mass       | -Inf | Inf |  xd  |  cm/s |
    | 8   | y-velocity of the center of mass       | -Inf | Inf |  yd  |  cm/s |
    | 9   | z-velocity of the center of mass       | -Inf | Inf |  zd  |  cm/s |
    | 10  | x-angular velocity of the body         | -Inf | Inf |  p   | rad/s |
    | 11  | y-angular velocity of the body         | -Inf | Inf |  q   | rad/s |
    | 12  | z-angular velocity of the body         | -Inf | Inf |  r   | rad/s |
    | 13  | angular velocity of the first rotor    | -Inf | Inf |  w0  | rad/s |
    | 14  | angular velocity of the second rotor   | -Inf | Inf |  w1  | rad/s |
    | 15  | angular velocity of the third rotor    | -Inf | Inf |  w2  | rad/s |
    | 16  | angular velocity of the fourth rotor   | -Inf | Inf |  w3  | rad/s |

    状态空间取值范围:
    | 索引 | 名称 | 最小值 | 最大值 | 单位 |
    |------|------|--------|--------|------|
    |    0 | x    |  -33.9 |  755.7 | cm   |
    |    1 | y    | -160.3 |   66.3 | cm   |
    |    2 | z    |  -58.4 |  233.0 | cm   |
    |    3 | q0   |    0.465 |    1.595 | rad  |
    |    4 | q1   |   -0.733 |    0.850 | rad  |
    |    5 | q2   |   -1.161 |    1.034 | rad  |
    |    6 | q3   |   -0.960 |    0.326 | rad  |
    |    7 | xd   | -172.3 | 1000.0 | cm/s |
    |    8 | yd   | -312.2 |  559.3 | cm/s |
    |    9 | zd   | -289.1 |  240.5 | cm/s |
    |   10 | p    |   -9.208 |   10.669 | rad/s |
    |   11 | q    |  -16.840 |   17.274 | rad/s |
    |   12 | r    |   -0.638 |    4.826 | rad/s |
    |   13 | w0   |  128.253 |  925.000 | rad/s |
    |   14 | w1   |  107.079 |  925.000 | rad/s |
    |   15 | w2   |   75.000 |  925.000 | rad/s |
    |   16 | w3   |   75.000 |  925.000 | rad/s |

    动作空间取值范围:
    | 索引 | 名称 | 最小值 | 最大值 | 单位 |
    |------|------|--------|--------|------|
    |    0 | w0d  |   -0.557 |    0.351 | N    |
    |    1 | w1d  |   -0.667 |    0.349 | N    |
    |    2 | w2d  |   -0.475 |    0.770 | N    |
    |    3 | w3d  |   -0.185 |    0.752 | N    |
    """
    def __init__(self, data_path, horizon=None):
        """
        初始化Quadcopter数据集
        
        Args:
            data_path (str): 数据文件路径
            horizon (int, optional): 轨迹长度限制
        """
        self.data_path = data_path
        self.horizon = horizon
        
        # 定义状态和动作维度
        self.state_dim = 17  # [x,y,z,q0,q1,q2,q3,xd,yd,zd,p,q,r,w0,w1,w2,w3]
        self.action_dim = 4   # [w0d,w1d,w2d,w3d]
        self.pos_dim = 3
        self.quat_dim = 14
        
        # 加载数据
        self.data = np.load(data_path)
        
        # 提取状态和动作
        self.states = self.data['Trajs']  # [1000, 200, 17]
        self.actions = self.data['Actions']  # [1000, 200, 4]

        print(f'statesshape:{self.states.shape}')
        print(f'actionshape:{self.actions.shape}')


        self.original_states = self.data['Trajs']  # [1000, 200, 17]
        self.original_actions = self.data['Actions']  # [1000, 200, 4]
        
        # 将位置和速度从米转换为厘米
        # self.states[:, :, :3] *= 100  # x, y, z 坐标转换为厘米
        # self.states[:, :, 7:10] *= 100  # xd, yd, zd 速度转换为厘米/秒

        # 对数据进行归一化
        self.normalize_data()

        

        # self.conditions = self.states[:,0,:] # [1000, 17]

        self.add_cond()
        

        
        # 如果指定了horizon，截取轨迹
        if self.horizon is not None:
            self.states = self.states[:, :self.horizon]
            self.actions = self.actions[:, :self.horizon]
        
        # 验证数据维度
        assert self.states.shape[-1] == self.state_dim, f"状态维度不匹配: 期望{self.state_dim}, 实际{self.states.shape[-1]}"
        assert self.actions.shape[-1] == self.action_dim, f"动作维度不匹配: 期望{self.action_dim}, 实际{self.actions.shape[-1]}"
        
        # 记录维度信息
        self.num_trajs = len(self.states)
        self.traj_length = self.states.shape[1]

        # self.compute_y_range_stats()
        # self.split_by_y_range()

    def add_cond(self):
        """
        添加条件：将每条路径的初始状态与y值范围拼接
        每条路径的y值范围为[a,b]，将初始状态与[a,a,b,b]拼接
        """
        # 获取每条路径的y值范围
        y_values = self.original_states[:, :, 1]  # [num_trajs, horizon]
        y_min = torch.from_numpy(y_values.min(axis=1))    # [num_trajs]
        y_max = torch.from_numpy(y_values.max(axis=1))    # [num_trajs]
        
        # 创建y值范围张量 [a,a,b,b]
        y_range = torch.stack([
            y_min, y_min, y_max, y_max
        ], dim=1)  # [num_trajs, 4]

        self.cond_normalizer = Normalizer(y_range)
        y_range = self.cond_normalizer.normalize(y_range)
        
        # 获取初始状态
        initial_states = torch.from_numpy(self.states[:, 0, :])  # [num_trajs, state_dim]
        
        # 将初始状态与y值范围拼接
        self.conditions = torch.cat([
            initial_states,  # [num_trajs, state_dim]
            y_range         # [num_trajs, 4]
        ], dim=1)  # [num_trajs, state_dim + 4]
        
        print(f"条件维度: {self.conditions.shape}")
        print(self.conditions[0:1])

    def compute_y_range_stats(self):
        """
        计算所有轨迹的 y 值最大/最小范围，以及全局统计
        """
        y_values = self.states[:, :, 1]  # [num_trajs, horizon]
        y_min = y_values.min(axis=1)    # 每条轨迹的最小 y
        y_max = y_values.max(axis=1)    # 每条轨迹的最大 y

        # 全局范围
        global_min_y = y_min.min()
        global_max_min_y = y_min.max()
        global_min_max_y = y_max.min()
        global_max_y = y_max.max()

        print("所有轨迹的 y 值范围统计：")
        print(f" - 所有轨迹最小值中的最小值   min(min_y) = {global_min_y:.6f}")
        print(f" - 所有轨迹最小值中的最大值   max(min_y) = {global_max_min_y:.6f}")
        print(f" - 所有轨迹最大值中的最小值   min(max_y) = {global_min_max_y:.6f}")
        print(f" - 所有轨迹最大值中的最大值   max(max_y) = {global_max_y:.6f}")

    def split_by_y_range(self):
        """
        使用全局统计结果重新划分三个集合 A, B, C：

        - A: min_y ≥ -160 且 max_y ≤ 66
        - B: min_y ≥ -110 且 max_y ≤ 53
        - C: min_y ≥ -70  且 max_y ≤ 48

        采用严格包含约束，并使用优先级策略 C > B > A
        """
        y_values = self.states[:, :, 1]
        y_min = y_values.min(axis=1)
        y_max = y_values.max(axis=1)

        # 各类掩码
        a_mask = (y_min >= -161) & (y_max <= 67)
        b_mask = (y_min >= -110) & (y_max <= 53)
        c_mask = (y_min >= -70) & (y_max <= 48)

        # 防止重复：C > B > A
        exclusive_c = c_mask
        exclusive_b = b_mask & (~exclusive_c)
        exclusive_a = a_mask & (~exclusive_b) & (~exclusive_c)

        # 应用掩码
        self.states_A = torch.from_numpy(self.states[exclusive_a])
        self.actions_A = torch.from_numpy(self.actions[exclusive_a])

        self.states_B = torch.from_numpy(self.states[exclusive_b])
        self.actions_B = torch.from_numpy(self.actions[exclusive_b])

        self.states_C = torch.from_numpy(self.states[exclusive_c])
        self.actions_C = torch.from_numpy(self.actions[exclusive_c])

        print("基于全局范围的轨迹划分（不重叠）：")
        print(f" - A [-160, 66]   : {len(self.states_A)} 条")
        print(f" - B [-110, 53]   : {len(self.states_B)} 条")
        print(f" - C [-70, 48]    : {len(self.states_C)} 条")

        v_A = torch.tensor([-160, 66])
        v_B = torch.tensor([-110, 53])
        v_C = torch.tensor([-70, 48])

        v_expanded_A = v_A.repeat_interleave(2)
        v_expanded_A = v_expanded_A.unsqueeze(0).repeat(len(self.states_A), 1)
        v_expanded_B = v_B.repeat_interleave(2)
        v_expanded_B = v_expanded_B.unsqueeze(0).repeat(len(self.states_B), 1)
        v_expanded_C = v_C.repeat_interleave(2)
        v_expanded_C = v_expanded_C.unsqueeze(0).repeat(len(self.states_C), 1)

        attr_A = torch.cat([self.states_A[:,0,:], v_expanded_A], dim=-1)
        attr_B = torch.cat([self.states_B[:,0,:], v_expanded_B], dim=-1)
        attr_C = torch.cat([self.states_C[:,0,:], v_expanded_C], dim=-1)
        self.attr = torch.cat([attr_A, attr_B, attr_C], dim=0)
        print(self.attr.shape)

        x_A = torch.cat([self.states_A, self.actions_A], dim=-1)
        x_B = torch.cat([self.states_B, self.actions_B], dim=-1)
        x_C = torch.cat([self.states_C, self.actions_C], dim=-1)
        self.x = torch.cat([x_A, x_B, x_C], dim=0)
        print(self.x.shape)

    def normalize_data(self):
        """
        按照不同的数据类型分别进行归一化
        """
        # 将数据转换为torch张量
        states_tensor = torch.from_numpy(self.states)
        actions_tensor = torch.from_numpy(self.actions)
        
        # 按照数据类型分别创建Normalizer
        # 位置数据 (x,y,z)
        pos_data = states_tensor[:, :, :3]
        self.pos_normalizer = Normalizer(pos_data)
        self.states[:, :, :3] = self.pos_normalizer.normalize(pos_data).numpy()
        
        # 四元数数据 (q0,q1,q2,q3)
        quat_data = states_tensor[:, :, 3:7]
        self.quat_normalizer = Normalizer(quat_data)
        self.states[:, :, 3:7] = self.quat_normalizer.normalize(quat_data).numpy()
        
        # 速度数据 (xd,yd,zd)
        vel_data = states_tensor[:, :, 7:10]
        self.vel_normalizer = Normalizer(vel_data)
        self.states[:, :, 7:10] = self.vel_normalizer.normalize(vel_data).numpy()
        
        # 角速度数据 (p,q,r)
        ang_vel_data = states_tensor[:, :, 10:13]
        self.ang_vel_normalizer = Normalizer(ang_vel_data)
        self.states[:, :, 10:13] = self.ang_vel_normalizer.normalize(ang_vel_data).numpy()
        
        # 转子速度数据 (w0,w1,w2,w3)
        rotor_vel_data = states_tensor[:, :, 13:17]
        self.rotor_vel_normalizer = Normalizer(rotor_vel_data)
        self.states[:, :, 13:17] = self.rotor_vel_normalizer.normalize(rotor_vel_data).numpy()
        
        # 动作数据 (w0d,w1d,w2d,w3d)
        self.action_normalizer = Normalizer(actions_tensor)
        self.actions = self.action_normalizer.normalize(actions_tensor).numpy()


    def unnormalize_states(self, states):
        """
        将归一化的状态数据反归一化回原始范围
        
        Args:
            states (torch.Tensor): 归一化的状态数据
            
        Returns:
            torch.Tensor: 反归一化后的状态数据
        """
        # 按照数据类型分别反归一化
        unnormalized_states = torch.zeros_like(states)
        
        # 位置数据
        unnormalized_states[:, :, :3] = self.pos_normalizer.unnormalize(states[:, :, :3])
        
        # 四元数数据
        unnormalized_states[:, :, 3:7] = self.quat_normalizer.unnormalize(states[:, :, 3:7])
        
        # 速度数据
        unnormalized_states[:, :, 7:10] = self.vel_normalizer.unnormalize(states[:, :, 7:10])
        
        # 角速度数据
        unnormalized_states[:, :, 10:13] = self.ang_vel_normalizer.unnormalize(states[:, :, 10:13])
        
        # 转子速度数据
        unnormalized_states[:, :, 13:17] = self.rotor_vel_normalizer.unnormalize(states[:, :, 13:17])
        
        return unnormalized_states
        
    def unnormalize_actions(self, actions):
        """
        将归一化的动作数据反归一化回原始范围
        
        Args:
            actions (torch.Tensor): 归一化的动作数据
            
        Returns:
            torch.Tensor: 反归一化后的动作数据
        """
        return self.action_normalizer.unnormalize(actions)

    def __len__(self):
        return self.num_trajs
    
    def __getitem__(self):
        """
        获取单个轨迹样本
        
        Returns:
            dict: 包含状态和动作的字典
        """
        return {
            'states': self.states,  # [horizon, state_dim]
            'actions': self.actions  # [horizon, action_dim]
        }
    
    def get_stats(self):
        """
        计算数据集的统计信息
        
        Returns:
            dict: 包含均值和标准差的字典
        """
        # 合并所有轨迹并转换为torch张量
        all_states = torch.from_numpy(self.states.reshape(-1, self.state_dim))
        all_actions = torch.from_numpy(self.actions.reshape(-1, self.action_dim))
        
        # 计算统计量
        stats = {
            'state_mean': torch.mean(all_states, dim=0),
            'state_std': torch.std(all_states, dim=0),
            'action_mean': torch.mean(all_actions, dim=0),
            'action_std': torch.std(all_actions, dim=0)
        }
        

        
        
        return stats


