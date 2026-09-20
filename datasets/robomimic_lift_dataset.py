import h5py
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from training.utils import Normalizer


def resolve_dataset_path(data_path):
    """Resolve a dataset path relative to the B2DP project root."""
    path = Path(data_path).expanduser()
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parents[1] / path

class RoboMimicLiftDataset(Dataset):
    """RoboMimic Lift任务的数据集类"""
    
    def __init__(self, data_path, horizon=None):
        """
        初始化RoboMimic Lift数据集
        
        Args:
            data_path: HDF5文件路径
            horizon: 轨迹长度 (可选，设为None时使用数据集最长轨迹长度)
        """
        super().__init__()
        self.data_path = resolve_dataset_path(data_path)
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"RoboMimic Lift dataset not found: {self.data_path}. "
                "Set data to an absolute path or a path relative to the B2DP project root."
            )

        # 加载数据
        with h5py.File(self.data_path, 'r') as f:
            demos = f['data']
            self.raw_trajectories = []

            # 提取所有演示
            for demo_id in demos.keys():
                demo = demos[demo_id]
                # 获取所有观测键 ['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_eef_quat_site', 'robot0_gripper_qpos', 'robot0_gripper_qvel', 'robot0_joint_pos', 'robot0_joint_pos_cos', 'robot0_joint_pos_sin', 'robot0_joint_vel']
                obs_keys = list(demo['obs'].keys())
                
                # 将各个观测连接成一个向量
                obs_list = []
                for key in obs_keys:
                    obs_list.append(np.array(demo['obs'][key]))
                obs = np.concatenate(obs_list, axis=-1)
                
                traj = {
                    'obs': obs,
                    'actions': np.array(demo['actions']),
                    'states': np.array(demo['states'])
                }
                self.raw_trajectories.append(traj)
        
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
        # observation_dim: 53, action_dim: 7
        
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
        
        print(f"已加载RoboMimic Lift数据集: {len(self.trajectories)}条轨迹，每条统一长度为{self.horizon}")
        print(f"观察维度: {self.observation_dim}, 动作维度: {self.action_dim}")
    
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
        
        raw_action_dim = self.actions.shape[-1]
        if raw_action_dim == 7:
            continuous_actions = torch.tensor(self.actions[..., :6])
            gripper_actions = torch.tensor(self.actions[..., 6])
            contact_actions = None
        elif raw_action_dim == 8:
            continuous_actions = torch.tensor(self.actions[..., :6])
            gripper_actions = torch.tensor(self.actions[..., 6])
            contact_actions = torch.tensor(self.actions[..., 7:])
            if not torch.all((contact_actions == 0) | (contact_actions == 1)):
                raise ValueError("contact_info must contain only 0 or 1")
        else:
            raise ValueError(
                f"RoboMimic Lift actions must have 7 or 8 dimensions, got {raw_action_dim}"
            )

        # Normalize only the six continuous end-effector controls.
        self.action_normalizer = Normalizer(continuous_actions)
        
        # 归一化数据
        self.observations_normalized = self.state_normalizer.normalize(torch.tensor(self.observations))
        continuous_actions_normalized = self.action_normalizer.normalize(continuous_actions)
        
        # Encode the one-dimensional gripper command as two classes.
        discrete_actions = gripper_actions
        # 将-1映射为0，1映射为1
        discrete_actions_mapped = (discrete_actions + 1) / 2
        
        # 对映射后的动作进行one-hot编码
        num_classes = 2  # 只有0和1两个类别
        discrete_actions_one_hot = torch.nn.functional.one_hot(discrete_actions_mapped.long(), num_classes=num_classes)
        
        # Preserve contact_info as the final model action dimension when present.
        action_parts = [continuous_actions_normalized, discrete_actions_one_hot]
        if contact_actions is not None:
            action_parts.append(contact_actions)
        self.actions_normalized = torch.cat(action_parts, dim=-1)
        
        # 更新动作维度
        self.action_dim = self.actions_normalized.shape[-1]
        
        # 创建最终的x_normalized
        self.x_normalized = torch.cat((self.observations_normalized, self.actions_normalized), dim=-1)
        print(f'x_normalized: {self.x_normalized.shape}')
        print(f'离散动作类别数: {num_classes}')
    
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