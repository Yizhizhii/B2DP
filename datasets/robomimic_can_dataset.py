import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from training.utils import Normalizer
import os

class RoboMimicCanDataset(Dataset):
    """RoboMimic Can任务的数据集类"""
    
    def __init__(self, data_path, horizon=None):
        """
        初始化RoboMimic Can数据集
        
        Args:
            data_path: HDF5文件路径或包含HDF5文件的目录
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
            self.horizon = horizon or 64
            print(f'使用指定horizon: {self.horizon}')
        
        # 处理并填充轨迹
        self._process_and_pad_data()
        
        # 创建归一化器
        self._create_normalizers()
        
        print(f"已加载RoboMimic Can数据集: {len(self.trajectories)}条轨迹，每条统一长度为{self.horizon}")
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
        
        # 创建组合表示 [observations, actions]
        self.states_actions = np.concatenate(
            [self.observations, self.actions], axis=-1
        )
        
        print(f"处理后保留{len(self.trajectories)}条有效轨迹")
        print(f"观察数组形状: {self.observations.shape}")
        print(f"动作数组形状: {self.actions.shape}")
    
    def _create_normalizers(self):
        """创建数据归一化器"""
        # 观察归一化器
        self.state_normalizer = Normalizer(torch.tensor(self.observations))
        
        # 检查动作维度
        print(f"动作形状: {self.actions.shape}")
        
        # 检查动作的最后一维的值分布
        last_dim_values = self.actions[..., -1].flatten()
        unique_values = np.unique(last_dim_values)
        print(f"动作最后一维的唯一值: {unique_values}")
        
        # 统计每个值的出现次数和比例
        value_counts = {}
        total = len(last_dim_values)
        for value in unique_values:
            count = np.sum(last_dim_values == value)
            percentage = (count / total) * 100
            value_counts[value] = (count, percentage)
        
        print("最后一维的值分布:")
        for value, (count, percentage) in value_counts.items():
            print(f"  值 {value}: {count}次 ({percentage:.2f}%)")
        
        # 根据分布判断是否是离散动作
        is_discrete = False
        if len(unique_values) <= 5:  # 如果唯一值很少，可能是离散动作
            # 检查是否所有值都在-1和1之间
            if np.all(np.abs(unique_values) <= 1.0001):  # 添加一点容差
                sorted_values = np.sort(unique_values)
                # 如果大部分值接近-1和1，那么可能是二值离散动作
                if len(sorted_values) == 2 and np.isclose(sorted_values[0], -1, atol=0.01) and np.isclose(sorted_values[1], 1, atol=0.01):
                    is_discrete = True
                    print("检测到标准二值离散动作 (-1, 1)")
                elif len(sorted_values) == 2:
                    print(f"检测到二值离散动作，但值不是标准的-1和1: {sorted_values}")
                    is_discrete = True
        
        # 动作归一化器（处理连续部分）
        continuous_actions = torch.tensor(self.actions[..., :-1] if is_discrete else self.actions)
        self.action_normalizer = Normalizer(continuous_actions)
        
        # 归一化数据
        self.observations_normalized = self.state_normalizer.normalize(torch.tensor(self.observations))
        continuous_actions_normalized = self.action_normalizer.normalize(continuous_actions)
        
        # 处理动作（可能包含离散部分）
        if is_discrete:
            print("使用one-hot编码处理离散动作")
            # 获取离散动作
            discrete_actions = torch.tensor(self.actions[..., -1])
            
            # 找出离散动作的取值范围
            min_value = discrete_actions.min().item()
            max_value = discrete_actions.max().item()
            
            # 将离散动作映射到[0, N-1]范围，用于one-hot编码
            if np.isclose(min_value, -1, atol=0.01) and np.isclose(max_value, 1, atol=0.01):
                # 标准情况：-1映射为0，1映射为1
                print("使用标准映射: -1 -> 0, 1 -> 1")
                discrete_actions_mapped = (discrete_actions + 1) / 2
                num_classes = 2
            else:
                # 非标准情况：直接使用唯一值的数量作为类别数
                print(f"使用自定义映射: 值范围 [{min_value}, {max_value}]")
                unique_values_tensor = torch.tensor(sorted(unique_values), dtype=torch.float32)
                value_to_index = {value.item(): i for i, value in enumerate(unique_values_tensor)}
                discrete_actions_mapped = torch.zeros_like(discrete_actions, dtype=torch.long)
                for value, index in value_to_index.items():
                    discrete_actions_mapped[torch.isclose(discrete_actions, torch.tensor(value), atol=0.01)] = index
                num_classes = len(unique_values)
            
            print(f"离散动作类别数: {num_classes}")
            
            # 对映射后的离散动作进行one-hot编码
            try:
                discrete_actions_one_hot = torch.nn.functional.one_hot(
                    discrete_actions_mapped.long(), num_classes=num_classes).float()
                
                # 将归一化的连续动作和one-hot编码的离散动作连接起来
                self.actions_normalized = torch.cat([continuous_actions_normalized, discrete_actions_one_hot], dim=-1)
                print(f"处理后动作维度: 连续部分 {continuous_actions_normalized.shape[-1]}, 离散部分 {discrete_actions_one_hot.shape[-1]}")
            except Exception as e:
                print(f"one-hot编码失败: {e}")
                print(f"离散动作值范围: [{discrete_actions_mapped.min()}, {discrete_actions_mapped.max()}]")
                print("回退到只使用连续动作")
                self.actions_normalized = continuous_actions_normalized
        else:
            print("未检测到离散动作，使用全连续表示")
            self.actions_normalized = continuous_actions_normalized
        
        # 更新动作维度
        self.action_dim = self.actions_normalized.shape[-1]
        
        # 创建最终的x_normalized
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