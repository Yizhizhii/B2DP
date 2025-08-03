# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""MountainCar数据集处理类"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
import json
from training.utils import Normalizer

class MountainCarDataset(Dataset):
    """MountainCar任务的数据集类"""

    def __init__(self, data_path, horizon=None):
        """
        初始化MountainCar数据集
        
        Args:
            data_path: JSONL文件路径
            horizon: 轨迹长度 (可选，设为None时使用数据集最长轨迹长度)
        """
        super().__init__()
        self.data_path = data_path
        
        # 加载数据
        self.raw_trajectories = self._load_data(data_path)
        print(f'原始轨迹数量: {len(self.raw_trajectories)}')
        
        # 数据维度
        self.observation_dim = 2  # 位置和速度
        self.action_dim = 1       # 离散动作（0,1,2）转为连续值
        
        # 自动设置horizon为最长轨迹长度
        if horizon is None and len(self.raw_trajectories) > 0:
            max_length = max(len(traj) for traj in self.raw_trajectories)
            self.horizon = max_length
            print(f'使用最长轨迹长度作为horizon: {self.horizon}')
        else:
            self.horizon = horizon or 200
            print(f'使用指定horizon: {self.horizon}')
        
        # 处理并填充轨迹
        self._process_and_pad_data()
        
        # 创建归一化器
        self._create_normalizers()
        
        print(f"已加载MountainCar数据集: {len(self.trajectories)}条轨迹，每条统一长度为{self.horizon}")
        print(f"观察维度: {self.observation_dim}, 动作维度: {self.action_dim}")
        
    def _load_data(self, data_path):
        """从JSONL文件加载原始数据"""
        trajectories = []
        current_trajectory = []
        
        with open(data_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                
                # 检查是否为新轨迹的开始
                if data["episode_starts"] == 1.0 and current_trajectory:
                    # 保存上一条轨迹
                    trajectories.append(current_trajectory)
                    current_trajectory = []
                
                # 添加到当前轨迹
                current_trajectory.append(data)
        
        # 添加最后一条轨迹(如果有)
        if current_trajectory:
            trajectories.append(current_trajectory)
        
        # 输出轨迹长度统计
        if trajectories:
            lengths = [len(traj) for traj in trajectories]
            print(f"轨迹长度统计 - 最短: {min(lengths)}, 最长: {max(lengths)}, 平均: {sum(lengths)/len(lengths):.1f}")
        
        return trajectories
    
    def _process_and_pad_data(self):
        """处理原始数据并对短轨迹进行填充"""
        padded_trajectories = []
        observations = []
        actions = []
        
        # 最小轨迹长度阈值 (过滤太短的轨迹)
        min_length_threshold = max(30, self.horizon // 10)  # 至少要有一定长度
        
        for traj in self.raw_trajectories:
            # 跳过太短的轨迹
            if len(traj) < min_length_threshold:
                continue
                
            # 提取轨迹数据
            traj_obs = []
            traj_acts = []
            
            for step in traj:
                # 观察: 位置和速度
                traj_obs.append(step["obs"])
                
                # 动作: 转为连续值 (-1, 0, 1)
                discrete_action = step["actions"]
                continuous_action = [(discrete_action - 1.0)]  # 0->-1, 1->0, 2->1
                traj_acts.append(continuous_action)
            
            # 对轨迹进行填充
            if len(traj_obs) < self.horizon:
                # 填充观察 (复制最后一个状态)
                last_obs = traj_obs[-1]
                while len(traj_obs) < self.horizon:
                    traj_obs.append(last_obs)
                
                # 填充动作 (复制最后一个动作)
                # print(f'traj_acts: {len(traj_acts[-1])}')
                last_act = list(str(0))
                while len(traj_acts) < self.horizon:
                    traj_acts.append(last_act)
            
            # 裁剪过长轨迹
            traj_obs = traj_obs[:self.horizon]
            traj_acts = traj_acts[:self.horizon]
            
            # 保存处理后的轨迹
            padded_trajectories.append(traj_obs)
            observations.append(traj_obs)
            actions.append(traj_acts)
        
        # 使用处理后的轨迹
        self.trajectories = padded_trajectories
        
        # 转换为Numpy数组
        self.observations = np.array(observations, dtype=np.float32)
        self.actions = np.array(actions, dtype=np.float32)
        
        # 创建组合表示 [observations, actions]
        self.states_actions = np.concatenate(
            [self.observations, self.actions], axis=-1
        )
        
        print(f"处理后保留{len(self.trajectories)}条有效轨迹")
        
    def _create_normalizers(self):
        """创建数据归一化器"""
        # 观察归一化器
        print(f'观察数组形状: {self.observations.shape}')
        self.state_normalizer = Normalizer(torch.tensor(self.observations))
        
        # 动作归一化器
        self.action_normalizer = Normalizer(self.actions)
        
        # 状态-动作组合归一化器
        self.normalizer = Normalizer(self.states_actions)
        
        # 归一化数据
        self.observations_normalized = self.state_normalizer.normalize(torch.tensor(self.observations))
        self.actions_normalized = self.action_normalizer.normalize(torch.tensor(self.actions))
        self.x_normalized = torch.cat((self.observations_normalized, self.actions_normalized), dim=-1)
        print(f'x_normalized: {self.x_normalized.shape}')
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        """获取指定索引的数据"""
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # 获取归一化的观察和动作
        x = torch.FloatTensor(self.x_normalized[idx])
        
        # 返回数据字典
        return {
            'observations': torch.FloatTensor(self.observations_normalized[idx]),
            'actions': torch.FloatTensor(self.actions_normalized[idx]),
            'x': x
        } 