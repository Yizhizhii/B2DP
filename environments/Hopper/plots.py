# -*- coding: utf-8 -*-
"""
Created on Thu Oct 31 10:32:09 2024

@author: Jean-Baptiste Bouvier

Hopper specific plotting functions
"""

import numpy as np
import os
import matplotlib.pyplot as plt


def plot_traj(env, Traj:np.ndarray, title:str = "", save_path = None):
    """Plots the important components of a Hopper trajectory."""
        
    assert len(Traj.shape) == 2, "Trajectory must be a 2D array"
    assert Traj.shape[1] == env.state_size, "Trajectory must contain the full state"
    N = Traj.shape[0] # number of steps of the trajectory before terminating
    time = np.arange(N)
    
    fig, ax = nice_plot()
    plt.title(title)
    plt.scatter(time, Traj[:, 1], s=10)
    plt.plot([0., time[-1]], [env.min_z, env.min_z], color="red")
    plt.ylabel("Hopper height (m)")
    plt.xlabel("timesteps")
    plt.show()
    if save_path is not None:
        plt.savefig(save_path)    
    
    fig, ax = nice_plot()
    plt.title(title)
    plt.scatter(time, Traj[:, 2]*180/np.pi, s=10)
    min_angle = env.angle_range[0]*180/np.pi
    max_angle = env.angle_range[1]*180/np.pi
    plt.plot([0., time[-1]], [min_angle, min_angle], color="red")
    plt.plot([0., time[-1]], [max_angle, max_angle], color="red")
    plt.ylabel("Top angle (deg)")
    plt.xlabel("timesteps")
    plt.show()
    if save_path is not None:
        plt.savefig(save_path)    
    
   
 
def traj_comparison(env, traj_1, label_1, traj_2, label_2, title:str = "", save_path=None,
                    traj_3=None, label_3=None, traj_4=None, label_4=None,
                    plot_height=True, legend_loc='best'):
    """Compares given Hopper trajectories."""
    
    assert len(traj_1.shape) == 2, "Trajectory 1 must be a 2D array"
    assert len(traj_2.shape) == 2, "Trajectory 2 must be a 2D array"
    if traj_3 is not None:
        assert len(traj_3.shape) == 2, "Trajectory 3 must be a 2D array"
    if traj_4 is not None:
        assert len(traj_4.shape) == 2, "Trajectory 4 must be a 2D array"
    
    time_1 = np.arange(traj_1.shape[0])
    time_2 = np.arange(traj_2.shape[0])
    time_max = max(time_1[-1], time_2[-1])

    plt.figure(figsize=(10, 8))
    
    fig, ax = nice_plot()
    if title is not None:
        plt.title(title)
    plt.plot(time_1, traj_1[:, 2]*180/np.pi, label=label_1, linewidth=3)
    plt.plot(time_2, traj_2[:, 2]*180/np.pi, label=label_2, linewidth=3)
    y_max = max(traj_1[:, 2].max(), traj_2[:, 2].max())
    y_min = min(traj_1[:, 2].min(), traj_2[:, 2].min())
    if traj_3 is not None:
        time_3 = np.arange(traj_3.shape[0])
        time_max = max(time_max, time_3[-1])
        plt.plot(time_3, traj_3[:, 2]*180/np.pi, label=label_3, linewidth=3)
        y_max = max(traj_3[:, 2].max(), y_max)
        y_min = min(traj_3[:, 2].min(), y_min)
    if traj_4 is not None:
        time_4 = np.arange(traj_4.shape[0])
        time_max = max(time_max, time_4[-1])
        plt.plot(time_4, traj_4[:, 2]*180/np.pi, label=label_4, linewidth=3)
        y_max = max(traj_4[:, 2].max(), y_max)
        y_min = min(traj_4[:, 2].min(), y_min)
    min_angle = env.angle_range[0]*180/np.pi
    max_angle = env.angle_range[1]*180/np.pi
    plt.plot([0., time_max], [min_angle, min_angle], color="red", linestyle="dashed", linewidth=1)
    plt.plot([0., time_max], [max_angle, max_angle], color="red", linestyle="dashed", linewidth=1)
    plt.ylabel("Top angle (deg)")
    plt.xlabel("timesteps")
    ax.set_ylim([max(-30, (y_min-0.1*abs(y_min))*180/np.pi), min(30, y_max*180/np.pi*1.1)])
    plt.legend(frameon=False, labelspacing=0.3, handletextpad=0.2, handlelength=0.9, loc=legend_loc)
    # plt.show()  
    # if save_path is not None:
    #     plt.savefig(save_path)   

    plt.close()  

    if plot_height:
        # plt.figure(figsize=(10, 8))
        fig, ax = nice_plot()
        if title is not None:
            plt.title(title)
        plt.plot(time_1, traj_1[:, 1], label=label_1, linewidth=3)
        plt.plot(time_2, traj_2[:, 1], label=label_2, linewidth=3)
        y_max = max(traj_1[:, 1].max(), traj_2[:, 1].max())
        y_min = min(traj_1[:, 1].min(), traj_2[:, 1].min())
        if traj_3 is not None:
            plt.plot(time_3, traj_3[:, 1], label=label_3, linewidth=3)
            y_max = max(traj_3[:, 1].max(), y_max)
            y_min = min(traj_3[:, 1].min(), y_min)
        if traj_4 is not None:
            plt.plot(time_4, traj_4[:, 1], label=label_4, linewidth=3)
            y_max = max(traj_4[:, 1].max(), y_max)
            y_min = min(traj_4[:, 1].min(), y_min)
        plt.plot([0., time_max], [env.min_z, env.min_z], color="red", linestyle="dashed", linewidth=1)
        plt.ylabel("Hopper height (m)")
        plt.xlabel("timesteps")
        ax.set_ylim([max(-5, y_min-0.1*abs(y_min)), min(5, y_max*1.1)])
        plt.legend(frameon=False, labelspacing=0.3, handletextpad=0.2, handlelength=0.9)
        # plt.show()
        if save_path is not None:
            plt.savefig(save_path)  
        # plt.close()

def plot_dots(env,
              Traj: np.ndarray,
              label: str = "trajectory",
              title: str = "",
              save_path=None,
              compression_ratio: float = 3.0,
              start_color: float = 0.2,
              end_color: float = 1.2,
              x_scale: float = 10.0,
              figsize: tuple = (10, 4),
              aspect: float = 0.2):
    """
    只绘制点、不连线，并可：
      - x 轴拉伸 (x_scale)
      - y 轴压缩 (compression_ratio)
      - 红色渐变(start_color→end_color)
      - 画布长宽比 (figsize)
      - 坐标轴纵横比 (aspect)。aspect < 1 越扁
    """

    assert Traj.ndim == 2 and Traj.shape[1] == env.state_size

    N = Traj.shape[0]
    time = np.arange(N)

    # 1) 创建指定大小的画布
    fig, ax = plt.subplots(figsize=figsize)
    # 2) nice_plot 样式
    plt.rcParams.update({'font.size': 16})
    ax.spines['bottom'].set_color('w')
    ax.spines['top'].set_color('w')
    ax.spines['right'].set_color('w')
    ax.spines['left'].set_color('w')

    if title:
        ax.set_title(title)

    # 3) 计算颜色渐变
    norm_time = time / (N - 1)
    adjusted = start_color + (end_color - start_color) * norm_time
    colors = plt.cm.Blues(adjusted)

    # 4) 作图：横向拉伸 x_scale，纵向压缩 compression_ratio
    x = time * x_scale
    y = Traj[:, 1] / compression_ratio
    ax.scatter(x, y, s=5, c=colors, label=label)

    # 5) 底部红线也做同样的拉伸/压缩
    z0 = env.min_z / compression_ratio
    ax.plot([x[0], x[-1]], [z0, z0], color="red", linestyle="dashed", linewidth=1)

    ax.set_ylabel(f"Hopper height (m) / {compression_ratio}")
    ax.set_xlabel("timesteps × " + str(x_scale))
    ax.legend(frameon=False, labelspacing=0.3, handletextpad=0.2, handlelength=0.9)

    # 6) 如果指定了 aspect，就改变坐标轴比例
    if aspect is not None:
        ax.set_aspect(aspect)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved dot plot to {save_path}")

    plt.close(fig)


def nice_plot():
    """Makes the plot nice"""
    fig = plt.gcf()
    ax = fig.gca()
    plt.rcParams.update({'font.size': 16})
    ax.spines['bottom'].set_color('w')
    ax.spines['top'].set_color('w') 
    ax.spines['right'].set_color('w')
    ax.spines['left'].set_color('w')
    
    return fig, ax


