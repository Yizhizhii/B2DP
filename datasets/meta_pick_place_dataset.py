# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Meta-Pick-Place数据集处理类"""

import os
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset
from training.utils import Normalizer

class MetaPickPlaceDataset(Dataset):
    """Meta-Pick-Place任务的数据集类"""

    def __init__(self, data_path, horizon=None):
        """
        初始化Meta-Pick-Place数据集
        
        Args:
            data_path: Parquet文件路径
            horizon: 轨迹长度 (可选，设为None时使用数据集默认长度)
        """
        super().__init__()
        self.data_path = data_path
        
        # 加载数据
        print(f"正在加载Meta-Pick-Place数据集: {data_path}")
        self.raw_data = self._load_data(data_path)
        print(f'原始数据条数: {len(self.raw_data)}')
        
        # 获取第一个样本的尺寸以推断维度
        first_obs = self.raw_data['continuous_observations'][0]
        first_act = self.raw_data['continuous_actions'][0]

        cti = self.raw_data['continuous_actions']
        # dis = self.raw_data['discrete_actions']
        # print(f'cti: {cti}')
        print(f'cti: {cti.shape}')
        print(cti[0].shape)

        exit(0)
        
        # 数据维度
        self.observation_dim = len(first_obs[0])  # 观察向量维度  
        self.action_dim = len(first_act[0])       # 动作向量维度
        
        # 自动设置horizon
        if horizon is None:
            self.horizon = len(first_obs)  # 使用数据中的轨迹长度
            print(f'使用数据中的轨迹长度作为horizon: {self.horizon}')
        else:
            self.horizon = horizon
            print(f'使用指定horizon: {self.horizon}')
        
        # 处理数据
        self._process_data()
        
        # 创建归一化器
        self._create_normalizers()
        
        print(f"已加载Meta-Pick-Place数据集: {len(self.trajectories)}条轨迹，每条长度为{self.horizon}")
        print(f"观察维度: {self.observation_dim}, 动作维度: {self.action_dim}")
    
    def _load_data(self, data_path):
        """从Parquet文件加载原始数据"""
        try:
            data = pd.read_parquet(data_path)
            return data
        except Exception as e:
            print(f"加载数据失败: {e}")
            raise
    
    def _process_data(self):
        """处理原始数据"""
        observations_list = []
        actions_list = []
        
        # 处理每条轨迹
        for idx in range(len(self.raw_data)):
            # 获取观察和动作序列
            obs_sequence = self.raw_data['continuous_observations'][idx]
            act_sequence = self.raw_data['continuous_actions'][idx]
            
            # 确保长度一致
            if len(obs_sequence) != len(act_sequence):
                print(f"警告: 轨迹 {idx} 的观察和动作长度不一致，将被跳过")
                continue
                
            # 处理轨迹长度
            if len(obs_sequence) > self.horizon:
                # 截断过长的轨迹
                obs_sequence = obs_sequence[:self.horizon]
                act_sequence = act_sequence[:self.horizon]
            elif len(obs_sequence) < self.horizon:
                # 填充过短的轨迹 (复制最后一个状态和动作)
                padding_obs = [obs_sequence[-1]] * (self.horizon - len(obs_sequence))
                padding_act = [act_sequence[-1]] * (self.horizon - len(act_sequence))
                obs_sequence = np.concatenate([obs_sequence, padding_obs])
                act_sequence = np.concatenate([act_sequence, padding_act])
            
            # 添加到列表
            observations_list.append(obs_sequence)
            actions_list.append(act_sequence)
        
        # 转换为Numpy数组
        self.observations = np.array(observations_list, dtype=np.float32)
        self.actions = np.array(actions_list, dtype=np.float32)
        
        # 创建轨迹列表
        self.trajectories = list(range(len(observations_list)))
        
        # 创建组合表示 [observations, actions]
        self.states_actions = np.concatenate(
            [self.observations.reshape(len(self.trajectories), self.horizon, -1), 
             self.actions.reshape(len(self.trajectories), self.horizon, -1)], 
            axis=-1
        )
        
        print(f"处理后得到{len(self.trajectories)}条有效轨迹")
        print(f"观察形状: {self.observations.shape}")
        print(f"动作形状: {self.actions.shape}")
        print(f"状态动作组合形状: {self.states_actions.shape}")
    
    def _create_normalizers(self):
        """创建数据归一化器"""
        # 观察归一化器
        print(f'正在创建观察归一化器...')
        observations_tensor = torch.tensor(self.observations.reshape(-1, self.observation_dim))
        self.state_normalizer = Normalizer(observations_tensor)
        
        # 动作归一化器
        print(f'正在创建动作归一化器...')
        actions_tensor = torch.tensor(self.actions.reshape(-1, self.action_dim))
        self.action_normalizer = Normalizer(actions_tensor)
        
        # 状态-动作组合归一化器
        print(f'正在创建状态-动作组合归一化器...')
        states_actions_tensor = torch.tensor(
            self.states_actions.reshape(-1, self.observation_dim + self.action_dim)
        )
        self.normalizer = Normalizer(states_actions_tensor)
        
        # 归一化数据
        print(f'正在归一化数据...')
        self.observations_normalized = self.state_normalizer.normalize(
            torch.tensor(self.observations.reshape(-1, self.observation_dim))
        ).reshape(len(self.trajectories), self.horizon, self.observation_dim)
        
        self.actions_normalized = self.action_normalizer.normalize(
            torch.tensor(self.actions.reshape(-1, self.action_dim))
        ).reshape(len(self.trajectories), self.horizon, self.action_dim)
        
        self.x_normalized = torch.cat(
            (self.observations_normalized, self.actions_normalized), dim=-1
        )
        
        print(f'归一化完成')
        print(f'x_normalized形状: {self.x_normalized.shape}')
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        """获取指定索引的数据"""
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # 获取归一化的观察和动作
        x = self.x_normalized[idx]
        
        # 返回数据字典
        return {
            'observations': self.observations_normalized[idx],
            'actions': self.actions_normalized[idx],
            'x': x
        } 