import torch
from torch.utils.data import Dataset
import numpy as np
import os
from training.utils import Normalizer, Z_Normalizer

class Walker2dDataset(Dataset):
    def __init__(self, data_path, horizon=None):
        self.data_path = data_path
        self.horizon = horizon

        H = self.horizon
        dataset = np.load(self.data_path)
        self.observation_dim = dataset['Trajs'].shape[2]
        self.action_dim = dataset['Actions'].shape[2]
        # print(f"observation_dim: {observation_dim}, action_dim: {action_dim}")

        self.original_states = dataset['Trajs'][:, :H]
        self.original_actions = dataset['Actions'][:, :H]

        self.x = np.concatenate((dataset['Trajs'][:, :H], dataset['Actions'][:, :H]), axis=2)
        self.x = torch.FloatTensor(self.x)
        self.x_raw = self.x.clone()

        self.original_attr = dataset['Trajs'][:, 0] # initial states of trajectories
        self.original_attr = torch.FloatTensor(self.original_attr)
        self.attr_dim = self.original_attr.shape[1]

        # global normalizer
        self.height = dataset['Trajs'][:, :, 1]  # 高度是第二个状态维度 (z坐标)
        self.state_normalizer = Normalizer(self.x[:, :, :self.observation_dim])           
        self.action_normalizer = Normalizer(self.x[:, :, self.observation_dim:])
        self.state_z_normalizer = Z_Normalizer(self.x[:, :, :self.observation_dim])
        
        # 标准化数据
        self.normalize_data()

        self.total_trajs = self.x.shape[0]

    def normalize_data(self):
        """
        按照不同的数据类型分别进行归一化
        """
        z_s = self.state_z_normalizer.normalize(self.x[:, :, :self.observation_dim])
        nor_s = self.state_normalizer.normalize(z_s)
        nor_a = self.action_normalizer.normalize(self.x[:, :, self.observation_dim:])
        nor_c = self.state_normalizer.normalize(self.original_attr)       

        self.x_normalized = torch.cat((nor_s, nor_a), dim=2)
        self.states = nor_s
        self.actions = nor_a
        self.attr_normalized = nor_c

    def __len__(self):
        return self.total_trajs
    
    def __getitem__(self):
        """
        获取单个轨迹样本
        
        Returns:
            dict: 包含状态和动作的字典
        """
        return {
            'states': self.states,  
            'actions': self.actions  
        }
    
    def get_stats(self):
        """
        计算数据集的统计信息
        
        Returns:
            dict: 包含均值和标准差的字典
        """
        # 合并所有轨迹并转换为torch张量
        s = self.x[:, :, :self.observation_dim].clone()
        a = self.x[:, :, self.observation_dim:].clone()
        a_x = self.x.clone()
        all_states = s.reshape(-1, self.observation_dim)
        all_actions = a.reshape(-1, self.action_dim)
        all_x = a_x.reshape(-1, self.observation_dim + self.action_dim)
        
        # 计算统计量
        stats = {
            'state_mean': torch.mean(all_states, dim=0),
            'action_mean': torch.mean(all_actions, dim=0),
            'x_mean': torch.mean(all_x, dim=0)
        }

        return stats 