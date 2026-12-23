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
    root="/home/alfbe/vla_pipeline/lerobot_combined"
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
    root = "/home/alfbe/vla_pipeline/lerobot_combined",
    delta_timestamps = delta_timestamps,
)

checkpoint = torch.load("/home/alfbe/checkpoints_combined/epoch_6_batch_999_o_0.643_version_1", weights_only=True)
policy.load_state_dict(checkpoint)
policy.to(device).eval()

#Ai-generated code to convert the gymnasium obs into something lerobot is able to process
def env_goal(raw_env):
    u = raw_env.unwrapped
    return (u.goal_site if hasattr(u, "goal_site") else u.goal_region).pose.p

def gym_to_lerobot_obs(gym_obs, raw_env, task_prompt, device):
    img = gym_obs["sensor_data"]["base_camera"]["rgb"]          # (B,128,128,3) uint8
    img = img.permute(0, 3, 1, 2).float().to(device) / 255.0

    size = tuple(cfg.input_features["observation.images.base_camera"].shape[1:])
    if tuple(img.shape[-2:]) != size:                           # dataset is 256x256
        img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)

    state = torch.cat([gym_obs["agent"]["qpos"], env_goal(raw_env)], dim=-1).float().to(device)

    return {
        "observation.images.base_camera": img,
        "observation.state": state,
        "task": [task_prompt] * state.shape[0],
    }
#Nothing beyond this point is AI-generated

#Evaluation copied from the maniskill docs and changed a lot to fit the current project
env_kwargs = dict(obs_mode="rgb")  #environment type recommended by Maniskill

# we define the task as exactly the same as for the training
tasks = {"PickCube-v1": "Pick up the cube and move it to the goal",
            "PushCube-v1": "Push the cube to the target",
            "PullCube-v1": "Pull the cube to the target",
            }


#The new setup requires three different gymnasium environment to be rendered
#Having these be built and removed over and over again most likely creates a lot of 
#problems, so we build only three here and just use them again and again
#this requires more memory, but is more robust, causing less of the issues described earlier. 
EVAL_ENVS = {}

for env_id, task in tasks.items():
    video_env = gym.make(
                env_id, #loops through the list of tasks
                num_envs=1, 
                reconfiguration_freq=1, 
                max_episode_steps = 100,
                **env_kwargs, 
                render_mode = "all", 
                # the default for ManiSkill is panda with 9 dof, so we need the env to match that.
                # "pd_ee_delta_pose" is a control mode with 9 dof, which is what we want
                #It is the controller the model uses, with 7 dimensions, being 3 for x, y, z and 3 for rotation as well as the gripper "openness"
                control_mode = "pd_ee_delta_pose")

    video_env = RecordEpisode(
        video_env,
        output_dir = f"/home/alfbe/videos/{env_id}",
        save_video = True,
        save_trajectory = False, 
        video_fps = 30,
    )

    obs, _  = video_env.reset(seed = 0)

    for i in range(200):
        obs = gym_to_lerobot_obs(obs, video_env, task, device = device)
        with torch.inference_mode():
            batch = preprocess(obs)
            action = policy.select_action(batch)
            action = postprocess(action)

        obs, _, terminated, truncated, info = video_env.step(action.cpu().numpy())

        if any(terminated) or any(truncated):
            obs, _ = video_env.reset()

    video_env.close()
    policy.reset()



