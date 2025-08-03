import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

class PushTDataset(Dataset):
    def __init__(self, data_path, horizon=None):
        """
        初始化PushT数据集
        Args:
            data_path: zarr数据集路径
            horizon: 轨迹长度，如果为None则使用完整长度
        """
        self.data_path = data_path
        self.horizon = horizon
        
        # 打开zarr数据集
        self.root = zarr.open(data_path, 'r')
        self.data = self.root['data']
        self.meta = self.root['meta']
        
        # 获取episode结束索引
        self.episode_ends = self.meta['episode_ends'][:]
        self.episode_starts = np.concatenate([[0], self.episode_ends[:-1]])
        
        # 计算状态和动作维度
        self.state_dim = self.data['state'].shape[1]  # 状态维度 (5)
        self.action_dim = self.data['action'].shape[1]  # 动作维度 (2)
        self.keypoint_dim = self.data['keypoint'].shape[1] * self.data['keypoint'].shape[2]  # 关键点维度 (9*2)
        # self.observation_dim = self.data['state'][:,:2].shape[1] + self.keypoint_dim
        self.observation_dim = self.data['state'].shape[1]

        if self.horizon is None:
            self.horizon = max(self.episode_ends - self.episode_starts)
        print(f"horizon: {self.horizon}")

    def __len__(self):
        return len(self.episode_starts)
        
    def __getitem__(self, idx):
        # 获取episode的起始和结束索引
        start_idx = self.episode_starts[idx]
        end_idx = self.episode_ends[idx]
        
        # 读取数据
        state = self.data['state'][start_idx:end_idx]
        action = self.data['action'][start_idx:end_idx]
        keypoint = self.data['keypoint'][start_idx:end_idx]
        
        # 构建观察序列
        # print(f'state.shape: {state.shape}')
        agent_pos = state[:,:2]
        """ 
        observation = np.concatenate([
            keypoint.reshape(keypoint.shape[0], -1), 
            agent_pos], axis=-1) 
        """
        observation = state

        print(f'pos:{action[-1]}')
        
        # 处理padding
        if len(observation) < self.horizon:
            pad_length = self.horizon - len(observation)
            observation = np.pad(observation, ((0, pad_length), (0, 0)), mode='edge')
            action = np.pad(action, ((0, pad_length), (0, 0)), mode='edge')
        elif len(observation) > self.horizon:
            observation = observation[:self.horizon]
            action = action[:self.horizon]
            
        # 转换为tensor
        observation = torch.FloatTensor(observation)
        action = torch.FloatTensor(action)
        cond = observation[0,:2]
        cond = torch.cat([observation[0], cond], dim=-1)
        
        return {
            'observations': observation,
            'actions': action,
            'conditions': cond,  # 返回轨迹起点作为条件
            'horizon': self.horizon
        }