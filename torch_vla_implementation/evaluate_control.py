import os
os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"

#We are going to be loading a lot of .mp4 files, so we need to allow our system to actually open them.
import resource
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
new = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
resource.setrlimit(resource.RLIMIT_NOFILE, (new, hard))
print("open-file limit:", soft, "->", new)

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
import torch.nn.functional as F
import math
import time
import matplotlib.pyplot as plt
import pandas as pd
import datetime
import random

#We silence a warning about a goal position later on
import logging
from mani_skill.utils.logging_utils import logger as ms_logger
ms_logger.setLevel(logging.ERROR)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using {device}")

#setting up dataset and dataloader
#dataset = LeRobotDataset(
#    repo_id= "local/pickcube",
#    root="/home/alfbe/vla_pipeline/lerobot_combined"
#)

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
# Should make the model make smarter decision at the cost of more compute
cfg.n_action_steps = 10 
#initializing the model with the right config for the dataset
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base", config = cfg)

#we make our pre and post processor because we need tokens, not text as well as normalization.
preprocess, postprocess = make_pre_post_processors(
    policy.config, #pretrained_path="lerobot/smolvla_base", this part silently ruined the result by taking the default values instead of the config ones. 
    # It overrode the config that we just initialized, meaning that normalization later on didn't work 
    dataset_stats=dataset.meta.stats,
) 


#We start by creating our evaluation functions, since the GPU now is quite finicky and we want them to be in memory first

#The gymnasium environment is built for testing ManiSkill robots without language instructions
#So we need to convert the gymnasium observation into something readable by the model, hence these functions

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
num_eval_envs = 64 #we run multiple environments at the same time, speeding up the evaluation
env_kwargs = dict(obs_mode="rgb")  #environment type recommended by Maniskill

# we define the task as exactly the same as for the training
tasks = {"PickCube-v1": "Pick up cube", #Pick up the cube and move it to the goal
            "PushCube-v1": "Push the cube to the target",
            "PullCube-v1": "Pull the cube to the target",
            }


#The new setup requires three different gymnasium environment to be rendered
#Having these be built and removed over and over again most likely creates a lot of 
#problems, so we build only three here and just use them again and again
#this requires more memory, but is more robust, causing less of the issues described earlier. 
EVAL_ENVS = {}

for env_id in tasks:
    raw_env = gym.make(
                env_id, #loops through the list of tasks
                num_envs=num_eval_envs, 
                reconfiguration_freq=1, 
                max_episode_steps = 100,
                **env_kwargs, 
                render_mode = "rgb_array", 
                # the default for ManiSkill is panda with 9 dof, so we need the env to match that.
                # "pd_ee_delta_pose" is a control mode with 9 dof, which is what we want
                control_mode = "pd_ee_delta_pose")

    EVAL_ENVS[env_id] = (raw_env, ManiSkillVectorEnv(raw_env, ignore_terminations=True, record_metrics=True))

#Slightly modified version of the ManiSkill evaluation function 
def evaluate(policy, rounds = 2):
    policy.eval()
    results = {}

    #Loops over and makes the three different environments and tasks for each
    for env_id, description in tasks.items():
        # evaluation loop, which will record metrics for complete episodes only
        metrics = defaultdict(list)
        raw_env, eval_envs = EVAL_ENVS[env_id]
        obs, _ = eval_envs.reset(seed=0)
        policy.reset()

        #actual evaluation very closely resembling the original demonstartion by ManiSkill
        for _ in range(rounds * 100):
            batch = gym_to_lerobot_obs(obs, raw_env, description, device = device)

            with torch.inference_mode():
                action = policy.select_action(preprocess(batch))
                action = postprocess(action)
            obs, raw, terminated, truncated, info = eval_envs.step(action.cpu().numpy())
            
            # note as there are no partial resets, truncated is True for all environments at the same time
            if truncated.any():
                policy.reset()
                for k, v in info["final_info"]["episode"].items():
                    metrics[k].append(v.float())
        #we don't close the envs as they need to stay open for next evaluation

        #We log the end and once successes for each task to know any differences
        once = torch.cat([x.flatten() for x in metrics["success_once"]]).mean().item()
        end = torch.cat([x.flatten() for x in metrics["success_at_end"]]).mean().item()
        results[env_id] = (once, end)
        print(f"{env_id} evaluation: once = {once:.3f}, end = {end:.3f}")

    once_avg = sum(r[0] for r in results.values()) / len(results)
    end_avg = sum(r[1] for r in results.values()) / len(results)
    return once_avg, end_avg, results

#policy.load_state_dict(torch.load("/home/alfbe/checkpoints/epoch_5_batch_399_o_0.617_bs_64", weights_only = True))
checkpoint = torch.load("/home/alfbe/checkpoints/epoch_5_batch_399_o_0.617_bs_64", weights_only=True)
policy.load_state_dict(checkpoint)
policy.to(device).eval()

evaluate(policy, rounds = 4)