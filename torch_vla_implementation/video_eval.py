"""
This script was used to create video rendering of the model performing actions for the lone task. 

"""


import os
os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
import faulthandler, signal
faulthandler.register(signal.SIGUSR1, all_threads=True)
import sapien.physx as physx
physx.enable_gpu()
import torch
import gymnasium as gym
import torch
from collections import defaultdict
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from math import floor
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader
from lerobot.configs.types import FeatureType
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.factory import resolve_delta_timestamps
import mani_skill.envs
from mani_skill.utils.wrappers.record import RecordEpisode
import torch.nn.functional as F
import math
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt
import pandas as pd
import datetime


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using {device}")

#setting up dataset and dataloader


dataset = LeRobotDataset(
    repo_id= "local/pickcube",
    root="/home/alfbe/vla_pipeline/lerobot_demos_goal"
)

#The base dataset has a mismatch between the expected feature names the actual feature names
# so we tell the model what features to expect
#Finding the features and the config for the model
features = dataset_to_policy_features(dataset.meta.features)
cfg = PreTrainedConfig.from_pretrained("lerobot/smolvla_base")
cfg.output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
cfg.input_features = {k: f for k, f in features.items() if k not in cfg.output_features}

# Make the model replan after 10 steps instead of the default 50. 
# Should make the model make smarter decision at the cost of more cumpute
cfg.n_action_steps = 10 
#initializing the model with the right config for the dataset
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base", config = cfg)

#we make our pre and post processor because we need tokens, not text as well as normalization.
preprocess, postprocess = make_pre_post_processors(
    policy.config, #pretrained_path="lerobot/smolvla_base", this part silently ruined the result by taking the default values instead of the config ones. 
    dataset_stats=dataset.meta.stats,
) 


#we remake the dataset with delta_timestamps
delta_timestamps = resolve_delta_timestamps(policy.config, dataset.meta)
dataset = LeRobotDataset(
    "local/pickcube",
    root = "/home/alfbe/vla_pipeline/lerobot_demos_goal",
    delta_timestamps = delta_timestamps,
)

checkpoint = torch.load("/home/alfbe/models/epoch_5_batch_399_o_0.617_bs_64", weights_only=True)
policy.load_state_dict(checkpoint)
policy.to(device).eval()

#Ai-gererated code to convert the gymnasium obs into something lerobot is able to process
def gym_to_lerobot_obs(gym_obs, task_prompt, device):
    img = gym_obs["sensor_data"]["base_camera"]["rgb"]          # (B,128,128,3) uint8
    img = img.permute(0, 3, 1, 2).float().to(device) / 255.0

    size = tuple(cfg.input_features["observation.images.base_camera"].shape[1:])
    if tuple(img.shape[-2:]) != size:                           # dataset is 256x256
        img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)

    state = torch.cat([gym_obs["agent"]["qpos"], gym_obs["extra"]["goal_pos"]], dim=-1).float().to(device)

    return {
        "observation.images.base_camera": img,
        "observation.state": state,
        "task": [task_prompt] * state.shape[0],
    }
#Nothing from this point on is AI-generated


video_env = gym.make(
    "PushCube-v1", 
    num_envs = 1, 
    obs_mode = "rgb", 
    max_episode_steps = 100,
    render_mode = "all", #we get all the camera and sensor feeds
    control_mode = "pd_ee_delta_pose" #again to have 9 dof
)

video_env = RecordEpisode(
    video_env,
    output_dir = "/home/alfbe/videos",
    save_video = True,
    save_trajectory = False, 
    video_fps = 30,
)

obs, _  = video_env.reset(seed = 0)

for i in range(200):
    obs = gym_to_lerobot_obs(obs, "pick up cube", device = device)
    with torch.inference_mode():
        batch = preprocess(obs)
        action = policy.select_action(batch)
        action = postprocess(action)

    obs, _, terminated, truncated, info = video_env.step(action.cpu().numpy())

    if any(terminated) or any(truncated):
        obs, _ = video_env.reset()

video_env.close()
policy.reset()