import torch
from torch.utils.data import Dataset
import numpy as np
import os
from training.utils import Normalizer

class HopperDataset(Dataset):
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
        self.height = dataset['Trajs'][:, :, 1]
        # self.y_normalizer = Normalizer(self.height)
        self.yA_normalizer = Normalizer(torch.tensor([1.10, 1.48]))
        self.yB_normalizer = Normalizer(torch.tensor([1.10, 1.497]))
        self.yC_normalizer = Normalizer(torch.tensor([1.07, 1.5548]))

        self.state_normalizer = Normalizer(self.x[:, :, :self.observation_dim])           
        self.action_normalizer = Normalizer(self.x[:, :, self.observation_dim:])
        
        # action only
        self.add_con()

        # SA / S / A
        # self.normalize_data()

        self.total_trajs = self.x.shape[0]


    def normalize_data(self):
        """
        按照不同的数据类型分别进行归一化
        """

        # self.condition_normalizer = Normalizer(self.attr)           
        nor_s = self.state_normalizer.normalize(self.x[:, :, :self.observation_dim])
        nor_a = self.action_normalizer.normalize(self.x[:, :, self.observation_dim:])
        nor_c = self.state_normalizer.normalize(self.original_attr)       

        self.x_normalized = torch.cat((nor_s, nor_a), dim=2)
        self.states = nor_s
        self.actions = nor_a
        self.attr_normalized = nor_c

    def add_con(self):
        dim1_values = self.x_raw[:, :, 1]
        max_y = dim1_values.max(dim=1).values

        A_min, A_max = 1.4181, 1.4800
        B_min, B_max = 1.4800, 1.4970
        C_min, C_max = 1.4970, 1.5548

        mask_A = (max_y >= A_min) & (max_y < A_max)
        mask_B = (max_y >= B_min) & (max_y < B_max)
        mask_C = (max_y >= C_min) & (max_y <= C_max)

        self.subset_A = self._build_subset_with_shared_scaling(mask_A, A_min, A_max, 'A')
        self.subset_B = self._build_subset_with_shared_scaling(mask_B, B_min, B_max, 'B')
        self.subset_C = self._build_subset_with_shared_scaling(mask_C, C_min, C_max, 'C')

        print("子集划分与归一化完成states/actions/cond 全局归一化：")
        print(f" - A [{A_min:.4f}, {A_max:.4f}) : {mask_A.sum().item()} 条")
        print(f" - B [{B_min:.4f}, {B_max:.4f}) : {mask_B.sum().item()} 条")
        print(f" - C [{C_min:.4f}, {C_max:.4f}] : {mask_C.sum().item()} 条")
        # ha max:1.479963779449463
        # ha min:1.1006797552108765
        # hb max:1.4969755411148071
        # hb min:1.1036697626113892
        # hc max:1.554783821105957
        # hc min:1.07611083984375

        # h_a = self.subset_A[]
        # exit(0)

        self.x_normalized = torch.cat([self.subset_A['x'], self.subset_B['x'], self.subset_C['x']], dim=0)
        self.attr_normalized = torch.cat([self.subset_A['cond_aug'], self.subset_B['cond_aug'], self.subset_C['cond_aug']], dim=0)

    def _build_subset_with_shared_scaling(self, mask, bound_min, bound_max, id):
        x = self.x_raw[mask]
        attr = self.original_attr[mask]
        states = x[:, :, :self.observation_dim]
        actions = x[:, :, self.observation_dim:]

        h = x[:, :, 1]

        if id == 'A':
            nor_y = self.yA_normalizer.normalize(h)
        elif id == 'B':
            nor_y = self.yB_normalizer.normalize(h)
        elif id == 'C':
            nor_y = self.yC_normalizer.normalize(h)
        else:
            print('Not implement!')
            exit(0)

        

        # 使用全局 normalizer
        nor_s = self.state_normalizer.normalize(states)

        # assign nor_y
        nor_s[:, :, 1] = nor_y

        # normalize action
        nor_a = self.action_normalizer.normalize(actions)

        nor_x = torch.cat([nor_s, nor_a], dim=2)

        
        if id == 'A':
            a_h = self.yA_normalizer.unnormalize(nor_x[:, :, 1])
            print(f'actual height range:{a_h.min()}, {a_h.max()}')
        elif id == 'B':
            a_h = self.yB_normalizer.unnormalize(nor_x[:, :, 1])
            print(f'actual height range:{a_h.min()}, {a_h.max()}')
        elif id == 'C':
            a_h = self.yC_normalizer.unnormalize(nor_x[:, :, 1])
            print(f'actual height range:{a_h.min()}, {a_h.max()}')
        else:
            print('Not implement!')
            exit(0)

        nor_cond = self.state_normalizer.normalize(attr)
        

        # 拼接 boundary 信息
        bound_raw = torch.tensor([bound_min, bound_min, bound_max, bound_max],
                             dtype=attr.dtype, device=attr.device).unsqueeze(0)
        bound_raw = bound_raw.expand(attr.shape[0], -1)  # [B, 4]

        padding = torch.zeros((attr.shape[0], 12 - 4), dtype=attr.dtype, device=attr.device)
        bound_full = torch.cat([bound_raw, padding], dim=1)  # [B, 12]

        # print(bound_full[0])

        # 使用 state_normalizer 进行归一化
        bound_normalized = self.state_normalizer.normalize(bound_full)  # [B, 12]
        bound_slice = bound_normalized[:, :4]
        # print(bound_slice)
        
        cond_aug = torch.cat([nor_cond, bound_slice], dim=1)  # [B, cond_dim + 4]
        # print(f'cond_aug:{cond_aug}')

        self.attr_dim = cond_aug.shape[-1]


        return {
            'x': nor_x,
            'states': nor_s,
            'actions': nor_a,
            'cond_aug': cond_aug
        }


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


