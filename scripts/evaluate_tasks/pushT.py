# example.py
import gymnasium as gym
import gym_pusht
import numpy as np
from PIL import Image
import os
from datetime import datetime
import torch
import pybullet as p

# 创建保存gif的目录 conda deactivate && conda activate pusht && python scripts/pushT.py
save_dir = 'output/gifs'
os.makedirs(save_dir, exist_ok=True)

# 加载采样数据
sample1_path = 'output/samples/sample2_0.pt'
sample2_path = 'output/samples/sample3_0.pt'
x_un1 = torch.load(sample1_path)
x_un2 = torch.load(sample2_path)

# 提取动作数据
actions1 = x_un1[0, :16, -2:].cpu()  
actions2 = x_un2[0, :16, -2:].cpu()
actions = torch.cat([actions1, actions2], dim=0)
print(f"加载的动作数据形状: {actions.shape}")

env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
observation, info = env.reset(options={"reset_to_state": [331.86529218,405.78162222, 315.78827883, 311.93291151,   0.98086858]})

# 存储图像序列
frames = []

# 使用采样数据中的动作
for i in range(min(1000, len(actions))):
    action = actions[i].numpy()  # 转换为numpy数组
    observation, reward, terminated, truncated, info = env.step(action)

    # 获取当前帧
    frame = env.render()
    # 将numpy数组转换为PIL图像
    img = Image.fromarray(frame)
    frames.append(img)

    if terminated or truncated:
        # 保存当前轨迹的gif
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        gif_path = os.path.join(save_dir, f'trajectory_{timestamp}.gif')
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=100,  # 每帧显示时间(ms)
            loop=0  # 无限循环
        )
        print(f"轨迹已保存为: {gif_path}")
        
        # 重置环境并清空帧列表
        observation, info = env.reset(options={"reset_to_state": [331.86529218,405.78162222, 315.78827883, 311.93291151,   0.98086858]})
        frames = []

def save_scene_image(c, output_path, width=640, height=480):
    """
    使用PyBullet保存场景截图
    """
    view_matrix = p.computeViewMatrix(
        cameraEyePosition=[1.4, -1.4, 1.4],
        cameraTargetPosition=[0, 0, 0],
        cameraUpVector=[0, 0, 1]
    )
    
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=60.0,
        aspect=float(width)/height,
        nearVal=0.1,
        farVal=100.0
    )
    
    # 获取图像
    _, _, rgba, _, _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )
    
    # 转换为RGB格式并保存
    import cv2
    rgb_array = np.array(rgba)
    rgb_array = rgb_array[:, :, :3]
    cv2.imwrite(output_path, cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR))

def save_scene_gif(c, frames, output_path, duration=100):
    """
    将多帧图像保存为GIF
    """
    import imageio
    imageio.mimsave(output_path, frames, duration=duration/1000.0)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
gif_path = os.path.join(save_dir, f'trajectory_{timestamp}.gif')
frames[0].save(
    gif_path,
    save_all=True,
    append_images=frames[1:],
    duration=100,  # 每帧显示时间(ms)
    loop=0  # 无限循环
)
print(f"轨迹已保存为: {gif_path}")
env.close()