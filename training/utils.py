import copy
import torch
import random
import itertools
import numpy as np
import matplotlib.pyplot as plt


class Normalizer():
    def __init__(self, x: torch.Tensor):
        """
        Global Min-Max Normalization to range [0, 1], using dataset-wide min/max (scalar).
        """
        if len(x.shape) == 1:
            self.min = x.min()
            self.max = x.max()
        elif len(x.shape) in [2, 3]:
            self.min = x.min()
            self.max = x.max()
        else:
            raise ValueError("Unsupported tensor shape for Normalizer")

        self.range = self.max - self.min
        if self.range == 0:
            self.range = 1e-8  # avoid division by zero

        print(f"[Global Min-Max] min: {self.min:.6f}, max: {self.max:.6f}, range: {self.range:.6f}")

    def normalize(self, x: torch.Tensor):
        """Normalize input tensor to [0, 1] using global min and max"""
        return (x - self.min) / self.range

    def unnormalize(self, x: torch.Tensor):
        """Recover original scale from normalized tensor"""
        return x * self.range + self.min

class Z_Normalizer():
    def __init__(self, x: torch.Tensor):
        """Normalizing states for the Diffusion, same mean std for all timesteps
        But different mean for each state"""
        if len(x.shape) == 1: # saved mean
            self.mean, self.std = x, 0.
        elif len(x.shape) == 2: # single trajectory
            self.mean, self.std = x.mean(dim=0), x.std(dim=0)
        elif len(x.shape) == 3: # dataset of trajectories
            self.mean, self.std = x.mean(dim=(0,1)), x.std(dim=(0,1))
        print(f"Normalization vector has shape {self.mean.shape}")
        
    def normalize(self, x: torch.Tensor):
        """Normalize a trajectory starting"""
        return (x - self.mean) / self.std
    
    def unnormalize(self, x: torch.Tensor):
        """Unnormalize a whole trajectory"""
        return x * self.std + self.mean  
    


    """ 
    class Normalizer():
    def __init__(self, x: torch.Tensor):

        if len(x.shape) == 1:  # saved min
            self.min, self.max = x, 1.  # set dummy max
        elif len(x.shape) == 2:  # single trajectory: (T, D)
            self.min, self.max = x.min(dim=0).values, x.max(dim=0).values
        elif len(x.shape) == 3:  # dataset of trajectories: (N, T, D)
            self.min, self.max = x.amin(dim=(0, 1)), x.amax(dim=(0, 1))
        self.range = self.max - self.min
        self.range[self.range == 0] = 1e-8  # avoid division by zero
        print(f"Min-Max Normalization: min shape {self.min.shape}, max shape {self.max.shape}")

    def normalize(self, x: torch.Tensor):

        print(f'selfmax:{self.max},selfmin:{self.min}')
        return (x - self.min) / self.range

    def unnormalize(self, x: torch.Tensor):

        return x * self.range + self.min """

@torch.no_grad()
def open_loop(env, s0: np.array, actions: torch.Tensor):
    """Compute the open-loop trajectory from s0 by applying the given actions

    Arguments:
        - s0 : initial state (state_size,)
        - actions : sequence of actions to apply open-loop (horizon, action_size)


    Returns: 
        - reward : total reward collected over the trajectory
        - survival : ratio of time steps before trajectory fails
        - resulting trajectory of size (horizon+1, state_size)
    """
    if type(actions) == torch.Tensor:
        actions = actions.cpu().numpy()
    if type(s0) == torch.Tensor:
        s0 = s0.cpu().numpy()
    assert len(actions.shape) == 2, f"actions must be a 2D array and not {actions.shape}"
    assert actions.shape[1] == env.action_size, f"actions have the wrong size {actions.shape[1]} instead of {env.action_size}"
    assert s0.shape == (env.state_size,), f"initial state s0 has the wrong size {s0.shape} instead of ({env.state_size},)"
     
    H, _ = actions.shape
    total_reward = 0.
    env.reset_to(s0)
    traj = np.zeros((H+1, env.state_size))
    traj[0] = s0
    
    for t in range(H):
        next_obs, reward, done, _, _ = env.step(actions[t])
        traj[t+1] = next_obs
        total_reward += reward
        if done: break
        
    return total_reward, (t+1)/H, traj[:t+2]


def A_loop(env, s0:torch.Tensor, A_pred:torch.Tensor, traj_len:int, attr:torch.Tensor = None,
                    N_s0:int=1, n_samples_per_s0:int=1):
    """
    Prediction of actions only. Selection based on the open-loop trajectory staying in-bounds the longest
    """

    n_samples = N_s0 * n_samples_per_s0

    action_size = 3
    state_size = 12

    assert A_pred.shape == (n_samples, traj_len, action_size)
    Trajs_pred = np.zeros((n_samples, traj_len, state_size))
    Trajs = np.zeros((N_s0, traj_len, state_size))
    Actions = np.zeros((N_s0, traj_len, action_size))
    Survivals = np.zeros(N_s0)
    Rewards = np.zeros(N_s0)
    
    for s_id in range(N_s0): # index of the s0
        largest_survival = 0 # It would be unfair to other planners to keep the one with highest reward, they don't do that
        for sample_id in range(n_samples_per_s0):
            i = s_id*n_samples_per_s0 + sample_id
            reward, survival, traj = open_loop(env, s0, A_pred[i, :-1])
            Trajs_pred[i, :traj.shape[0]] = traj
            if survival > largest_survival:
                largest_survival = survival
                rwd_survivor = reward
                best_sample_id = sample_id # keep the sample that stays in bounds the longest
            
        Trajs[s_id] = Trajs_pred[s_id*n_samples_per_s0 + best_sample_id].copy()
        Actions[s_id] = A_pred[s_id*n_samples_per_s0 + best_sample_id].cpu().numpy()
        Survivals[s_id] = largest_survival
        Rewards[s_id] = rwd_survivor
    
    return Trajs, Actions, Rewards, Survivals

def vertices(LBs, UBs):
    """Calculates all the vertices corresponding to the hyperrectangle defined by LBs and UBs."""
    N = LBs.shape[0]
    m = LBs.shape[1]
    assert LBs.shape == UBs.shape, "Lower_Bounds and Upper_Bounds must have the same shape"

    L = list(itertools.product(range(2), repeat=m))

    if type(LBs) == torch.Tensor:
        LBs_UBs = torch.cat((LBs.reshape(N,1,m), UBs.reshape(N,1,m)), dim=1)
        v = torch.zeros(N, 2**m, m)
        cols = torch.arange(m)
        for i in range(2**m):
            rows = torch.tensor(L[i])
            v[:,i] = LBs_UBs[:, rows, cols]
            
    elif type(LBs) == np.ndarray:
        LBs_UBs = np.concatenate((LBs.reshape(N,1,m), UBs.reshape(N,1,m)), axis=1)
        v = np.zeros((N, 2**m, m))
        cols = np.arange(m)
        for i in range(2**m):
            v[:,i] = LBs_UBs[:, L[i], cols]
    
    else:
        raise Exception("Bounds are neither torch.Tensor nor numpy.ndarray")
        
    return v
