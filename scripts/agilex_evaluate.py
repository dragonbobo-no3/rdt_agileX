#!/home/lin/software/miniconda3/envs/aloha/bin/python
# -- coding: UTF-8
"""
#!/usr/bin/python3
"""

import argparse
import sys
import threading
import time
import yaml
from collections import deque

import numpy as np
import torch
from PIL import Image as PImage
import cv2
import matplotlib.pyplot as plt


from data.hdf5_vla_dataset_14 import HDF5VLADataset
from configs.state_vec import STATE_VEC_IDX_MAPPING
from scripts.agilex_model_from_dataset import create_model

# sys.path.append("./")

CAMERA_NAMES = ['cam_high', 'cam_right_wrist', 'cam_left_wrist']

observation_window = None

lang_embeddings = None

# debug
preload_images = None
chunk_size = 16  # The chunk size for action publishing, can be adjusted based on your task requirements
ctrl_freq = 30  # Control frequency, can be adjusted based on your task requirements

# Initialize the model
def make_policy(args):
    with open(args.config_path, "r") as fp:
        config = yaml.safe_load(fp)
    args.config = config
    
    # pretrained_text_encoder_name_or_path = "google/t5-v1_1-xxl"
    pretrained_vision_encoder_name_or_path = "google/siglip-so400m-patch14-384"
    model = create_model(
        args=args.config, 
        dtype=torch.bfloat16,
        pretrained=args.pretrained_model_name_or_path,
        # pretrained_text_encoder_name_or_path=pretrained_text_encoder_name_or_path,
        pretrained_vision_encoder_name_or_path=pretrained_vision_encoder_name_or_path,
        control_frequency=ctrl_freq,
    )

    return model


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


# Interpolate the actions to make the robot move smoothly
def interpolate_action(args, prev_action, cur_action):
    steps = np.array(args.arm_steps_length)
    diff = np.abs(cur_action - prev_action)
    step = np.ceil(diff / steps).astype(int)
    step = np.max(step)
    step = min(step, 100)  # 限制最大插值步数
    if step <= 1:
        return cur_action[np.newaxis, :]
    new_actions = np.linspace(prev_action, cur_action, step + 1)
    return new_actions[1:]


def get_config(args):
    config = {
        'episode_len': args.max_publish_step,
        'state_dim': 7,
        'chunk_size': args.chunk_size,
        'camera_names': CAMERA_NAMES,
    }
    return config


# Get the observation from the dataset
def get_observation(args):
    dataset = HDF5VLADataset()
    episode_idx = 0
    sample = dataset.parse_hdf5_file_full(dataset.file_paths[episode_idx])

    obs = {}
    obs['qpos'] = sample['state']  # shape: (T, state_dim)
    # 直接把图片字段加进去
    for cam in ['cam_high', 'cam_left_wrist', 'cam_right_wrist']:
        if cam in sample:
            obs[cam] = sample[cam]
    return obs

# RDT inference
def inference_fn(args, config, policy, t, obs):
    
    global lang_embeddings
    time1 = time.time()
    # 直接用传入的 obs
    image_arrs = [
        obs[config['camera_names'][0]][max(t - 1, 0)],
        obs[config['camera_names'][2]][max(t - 1, 0)],
        obs[config['camera_names'][1]][max(t - 1, 0)],
        obs[config['camera_names'][0]][t],
        obs[config['camera_names'][2]][t],
        obs[config['camera_names'][1]][t]
    ]
    for i in range(len(image_arrs)):
        image_arrs[i] = cv2.imdecode(np.frombuffer(image_arrs[i], np.uint8), cv2.IMREAD_COLOR)
    proprio = torch.from_numpy(obs['qpos'][t]).float().cuda()
    images = [PImage.fromarray(arr) if arr is not None else None for arr in image_arrs]
    proprio = proprio.unsqueeze(0)
    actions = policy.step(
        proprio=proprio,
        images=images,
        text_embeds=lang_embeddings
    ).squeeze(0).cpu().numpy()
    print(f"Model inference time: {time.time() - time1} s")
    return actions


def _unformat_action_to_joint(action):
    """
    Unformat the unified action vector into the joint action to be executed.

    Args:
        action (torch.Tensor): The unified action vector to be unformatted. 
            ([B, N, 128])
    
    Returns:
        joints (torch.Tensor): The unformatted robot joint action. 
            qpos ([B, N, 14]).
    """
    AGILEX_STATE_INDICES = [
        STATE_VEC_IDX_MAPPING[f"right_arm_joint_{i}_pos"] for i in range(6)
    ] + [
        STATE_VEC_IDX_MAPPING[f"right_gripper_open"]
    ]
    action_indices = AGILEX_STATE_INDICES
    joints = action[:, :, action_indices]
    
    # Rescale the gripper back to the action range
    # Note that the action range and proprioception range are different
    # for Mobile ALOHA robot
    bias = 180 * 1000 / np.pi
    joints = joints * torch.tensor(
        [[[bias, bias, bias, bias, bias, bias, 80000]]],
        device=joints.device, dtype=joints.dtype
    )
    
    return joints

# Main loop for the manipulation task
def model_inference(args, config):
    global lang_embeddings
    
    # Load rdt model
    policy = make_policy(args)
    
    lang_dict = torch.load(args.lang_embeddings_path)
    print(f"Running with instruction: \"{lang_dict['instruction']}\" from \"{lang_dict['name']}\"")
    lang_embeddings = lang_dict["embeddings"]
    
    max_publish_step = config['episode_len']
    chunk_size = config['chunk_size']

    # 只读取一次数据
    obs = get_observation(args)
    episode_len = obs['qpos'].shape[0]  # 直接用观测长度
    print(f"Episode length: {episode_len}, Max publish step: {max_publish_step}")

    max_publish_step = config['episode_len']
    chunk_size = config['chunk_size']

     # 用于保存推理结果和真值
    pred_actions = []
    gt_actions = []
    with torch.inference_mode():
        t = 0
        pre_action = np.zeros(config['state_dim'])
        action_buffer = np.zeros([chunk_size, config['state_dim']])
        while t < episode_len:
            if t % chunk_size == 0:
                t0 = time.time()
                action_buffer = inference_fn(args, config, policy, t, obs).copy()
                print(f"inference_time:{time.time()-t0}")
            raw_action = action_buffer[t % chunk_size]
            action = raw_action
            # 保存推理结果
            pred_actions.append(action.copy())
            # 保存动作真值
            gt_action_full = obs['qpos'][t][np.newaxis, np.newaxis, :]  # shape (1, 1, 128)
            gt_action_7d = _unformat_action_to_joint(torch.from_numpy(gt_action_full)).squeeze().cpu().numpy()  # shape (7,)
            gt_actions.append(gt_action_7d.copy())

            if args.use_actions_interpolation:
                interp_actions = interpolate_action(args, pre_action, action)
            else:
                interp_actions = action[np.newaxis, :]
            t += 1
            print("Published Step", t)
            pre_action = action.copy()

    # 转为 numpy 数组
    pred_actions = np.array(pred_actions)  # shape: (T, state_dim)
    gt_actions = np.array(gt_actions)      # shape: (T, state_dim)
    print(pred_actions.shape, gt_actions.shape)

    # 可视化
    num_dims = gt_actions.shape[1]
    fig, axes = plt.subplots(num_dims, 1, figsize=(12, 2 * num_dims), sharex=True)
    for i in range(num_dims):
        ax = axes[i]
        ax.plot(gt_actions[:, i], label=f"GT dim {i}", linestyle='--')
        ax.plot(pred_actions[:, i], label=f"Pred dim {i}", alpha=0.7)
        ax.set_ylabel(f"Dim {i}")
        ax.legend()
    axes[-1].set_xlabel("Timestep")
    fig.suptitle("Model Prediction vs Ground Truth Actions (Each Dim)")
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_publish_step', action='store', type=int, 
                        help='Maximum number of action publishing steps', default=10000, required=False)
    parser.add_argument('--seed', action='store', type=int, 
                        help='Random seed', default=None, required=False)
    
    
    parser.add_argument('--chunk_size', action='store', type=int, 
                        help='Action chunk size',
                        default=16, required=False)
    parser.add_argument('--arm_steps_length', action='store', type=float, 
                        help='The maximum change allowed for each joint per timestep',
                        default=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.2], required=False)

    parser.add_argument('--use_actions_interpolation', action='store_true',
                        help='Whether to interpolate the actions if the difference is too large',
                        default=False, required=False)
    
    parser.add_argument('--config_path', type=str, default="configs/base.yaml", 
                        help='Path to the config file')
    # parser.add_argument('--cfg_scale', type=float, default=2.0,
    #                     help='the scaling factor used to modify the magnitude of the control features during denoising')
    parser.add_argument('--pretrained_model_name_or_path', type=str, required=True, help='Name or path to the pretrained model')
    
    parser.add_argument('--lang_embeddings_path', type=str, required=True, 
                        help='Path to the pre-encoded language instruction embeddings')
    
    args = parser.parse_args()
    return args


def main():
    args = get_arguments()
    if args.seed is not None:
        set_seed(args.seed)
    config = get_config(args)
    model_inference(args, config)


if __name__ == '__main__':
    main()
