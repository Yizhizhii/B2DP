import os
import numpy as np
import torch
from torch.utils.data import Dataset
import h5py

class SquareDataset(Dataset):
    """RoboMimic Square任务的数据集类"""
    
    def __init__(self, data_path, horizon=None):
        """
        初始化RoboMimic Square数据集
        
        Args:
            data_path: HDF5文件路径
            horizon: 轨迹长度 (可选，设为None时使用数据集最长轨迹长度)
        """
        super().__init__()
        self.data_path = data_path
        self.raw_trajectories = []
        
        # 加载数据
        self._load_data(data_path)
        
        print(f'原始轨迹数量: {len(self.raw_trajectories)}')
        
        # 打印第一条轨迹的形状信息用于调试
        if len(self.raw_trajectories) > 0:
            print(f"第一条轨迹的观察形状: {self.raw_trajectories[0]['obs'].shape}")
            print(f"第一条轨迹的动作形状: {self.raw_trajectories[0]['actions'].shape}")
            print(f"第一条轨迹的状态形状: {self.raw_trajectories[0]['states'].shape}")
        
        # 数据维度
        if len(self.raw_trajectories) > 0:
            observation_dim = self.raw_trajectories[0]['obs'].shape[-1]
            action_dim = self.raw_trajectories[0]['actions'].shape[-1]
        else:
            observation_dim = 0
            action_dim = 0

        self.observation_dim = observation_dim
        self.action_dim = action_dim

        print(f'observation_dim: {observation_dim}, action_dim: {action_dim}')
        
        # 自动设置horizon为最长轨迹长度
        if horizon is None and len(self.raw_trajectories) > 0:
            max_length = max(len(traj['actions']) for traj in self.raw_trajectories)
            self.horizon = max_length
            print(f'使用最长轨迹长度作为horizon: {self.horizon}')
        else:
            self.horizon = horizon or 236  # 236是数据集的最长轨迹长度
            print(f'使用指定horizon: {self.horizon}')
        
        # 处理并填充轨迹
        self._process_and_pad_data()
        
        print(f"已加载RoboMimic Square数据集: {len(self.trajectories)}条轨迹，每条统一长度为{self.horizon}")
        print(f"观察维度: {self.observation_dim}, 动作维度: {self.action_dim}")
    
    def _load_data(self, data_path):
        """加载数据，支持单个文件或目录"""
        if os.path.isdir(data_path):
            # 如果是目录，加载所有HDF5文件
            files = [os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith('.hdf5')]
            if not files:
                raise ValueError(f"未在 {data_path} 找到HDF5文件")
            
            for file_path in files:
                self._load_file(file_path)
        else:
            # 单个文件
            self._load_file(data_path)
    
    def _load_file(self, file_path):
        """从单个HDF5文件加载数据"""
        try:
            with h5py.File(file_path, 'r') as f:
                # 检查文件结构
                if 'data' in f:
                    demos = f['data']
                else:
                    # 直接使用根目录
                    demos = f
                
                # 提取所有演示
                for demo_id in demos.keys():
                    demo = demos[demo_id]
                    
                    # 检查必要的键
                    if 'obs' not in demo or 'actions' not in demo:
                        print(f"警告: 演示 {demo_id} 中缺少必要的键，跳过")
                        continue
                    
                    # 检查obs是否是组结构
                    if hasattr(demo['obs'], 'keys'):
                        # 获取所有观测键
                        obs_keys = list(demo['obs'].keys())
                        
                        # 将各个观测连接成一个向量
                        obs_list = []
                        for key in obs_keys:
                            obs_data = np.array(demo['obs'][key])
                            obs_list.append(obs_data)
                        
                        # 展平各个观测并连接
                        flattened_obs_list = []
                        for obs_component in obs_list:
                            if len(obs_component.shape) > 2:  # 如果形状超过2维，需要展平
                                obs_component = obs_component.reshape(obs_component.shape[0], -1)
                            flattened_obs_list.append(obs_component)
                        
                        obs = np.concatenate(flattened_obs_list, axis=-1)
                    else:
                        # 如果obs不是组结构，直接使用
                        obs = np.array(demo['obs'])
                    
                    # 获取动作和状态数据
                    actions = np.array(demo['actions'])
                    
                    # 获取状态数据（如果存在）
                    if 'states' in demo:
                        states = np.array(demo['states'])
                    else:
                        # 如果没有states字段，使用obs作为states
                        states = obs.copy()
                    
                    # 创建轨迹
                    traj = {
                        'obs': obs,
                        'actions': actions,
                        'states': states
                    }
                    self.raw_trajectories.append(traj)
                    
            print(f"从 {file_path} 加载了 {len(self.raw_trajectories)} 条轨迹")
        except Exception as e:
            print(f"加载 {file_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def _process_and_pad_data(self):
        """处理原始数据并对短轨迹进行填充"""
        padded_trajectories = []
        observations = []
        actions = []
        
        for traj in self.raw_trajectories:
            # 提取轨迹数据
            traj_obs = traj['obs']
            traj_acts = traj['actions']
            
            # 对轨迹进行填充
            if len(traj_obs) < self.horizon:
                # 填充观察 (复制最后一个状态)
                last_obs = traj_obs[-1]
                while len(traj_obs) < self.horizon:
                    traj_obs = np.vstack([traj_obs, last_obs])
                
                # 填充动作 (复制最后一个动作)
                last_act = traj_acts[-1]
                while len(traj_acts) < self.horizon:
                    traj_acts = np.vstack([traj_acts, last_act])
            
            # 裁剪过长轨迹
            traj_obs = traj_obs[:self.horizon]
            traj_acts = traj_acts[:self.horizon]
            
            # 保存处理后的轨迹
            padded_trajectories.append({
                'obs': traj_obs,
                'actions': traj_acts
            })
            observations.append(traj_obs)
            actions.append(traj_acts)
        
        # 使用处理后的轨迹
        self.trajectories = padded_trajectories
        
        # 转换为Numpy数组
        self.observations = np.array(observations, dtype=np.float32)
        self.actions = np.array(actions, dtype=np.float32)
        
        # 处理动作的离散部分 (对最后一维进行one-hot编码)
        # 获取最后一个维度的动作值并映射到[0,1]
        discrete_actions = np.array(self.actions[..., -1])
        # 将-1映射为0，1映射为1
        discrete_actions_mapped = (discrete_actions + 1) / 2
        
        # 创建one-hot编码的动作
        num_classes = 2  # 只有0和1两个类别
        discrete_actions_one_hot = np.zeros((self.actions.shape[0], self.actions.shape[1], num_classes), dtype=np.float32)
        for i in range(self.actions.shape[0]):
            for j in range(self.actions.shape[1]):
                discrete_actions_one_hot[i, j, int(discrete_actions_mapped[i, j])] = 1.0
        
        # 使用连续部分和one-hot编码的离散部分创建新的动作数组
        continuous_actions = self.actions[..., :-1]  # 除了最后一个维度的所有动作
        self.actions_processed = np.concatenate([continuous_actions, discrete_actions_one_hot], axis=-1)
        
        # 更新动作维度
        self.action_dim = self.actions_processed.shape[-1]
        
        # 创建最终的x (无需归一化)
        self.x = np.concatenate([self.observations, self.actions_processed], axis=-1)
        
        # 打印处理信息
        print(f"处理后保留{len(self.trajectories)}条有效轨迹")
        print(f"观察数组形状: {self.observations.shape}")
        print(f"原始动作数组形状: {self.actions.shape}")
        print(f"处理后动作数组形状: {self.actions_processed.shape}")
        print(f"x形状: {self.x.shape}")
        print(f"离散动作类别数: {num_classes}")
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        """获取指定索引的数据"""
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # 获取数据
        observations = torch.FloatTensor(self.observations[idx])
        actions = torch.FloatTensor(self.actions_processed[idx])
        x = torch.FloatTensor(self.x[idx])
        
        # 返回数据字典
        return {
            'observations': observations,
            'actions': actions,
            'x': x
        }
    
    def convert_to_original_action(self, processed_action):
        """将处理后的动作转换回原始动作格式"""
        if isinstance(processed_action, torch.Tensor):
            processed_action = processed_action.detach().cpu().numpy()
        
        if len(processed_action.shape) == 1:
            # 单个动作
            continuous_part = processed_action[:-2]  # 连续部分
            discrete_part = processed_action[-2:]    # 离散部分(one-hot)
            
            # 将one-hot转回离散值
            discrete_value = 1 if np.argmax(discrete_part) == 1 else -1
            
            # 组合动作
            original_action = np.concatenate([continuous_part, [discrete_value]])
        else:
            # 批量动作
            continuous_part = processed_action[..., :-2]  # 连续部分
            discrete_part = processed_action[..., -2:]    # 离散部分(one-hot)
            
            # 将one-hot转回离散值
            discrete_value = 2 * np.argmax(discrete_part, axis=-1) - 1  # 从[0,1]转回[-1,1]
            discrete_value = discrete_value.reshape(discrete_value.shape + (1,))
            
            # 组合动作
            original_action = np.concatenate([continuous_part, discrete_value], axis=-1)
        
        return original_action 