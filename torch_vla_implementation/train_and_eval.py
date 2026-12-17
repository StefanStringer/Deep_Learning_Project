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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using {device}")


#setting up dataset and dataloader
dataset = LeRobotDataset(
    repo_id= "local/pickcube",
    root="/lerobot_demos_goal"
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

#we remake the dataset with delta_timestamps
# This makes the dataset have time values rather than frame values, which is needed for the smolVLA model
delta_timestamps = resolve_delta_timestamps(policy.config, dataset.meta)
dataset = LeRobotDataset(
    "local/pickcube",
    root = "lerobot_demos_goal",
    delta_timestamps = delta_timestamps,
)

# we define out different losses so that we can test the difference between them later
_orig_mse = F.mse_loss

def _huber(input, target, reduction="mean"):
    # smooth-L1 gives a squared error for small residuals and then it is linear for large ones
    return F.smooth_l1_loss(input, target, beta=1.0, reduction=reduction)

def forward_with_loss(policy, batch, loss_mode="mse"):
    if loss_mode == "huber":
        F.mse_loss = _huber
    try:
        loss, info = policy.forward(batch)
    finally:
        F.mse_loss = _orig_mse
    return loss, info

#The gymnasium environment is built for testing ManiSkill robots without language instructions
#So we need to convert the gymnasium observation into something readable by the model, hence this function

#Ai-generated code to convert the gymnasium obs into something lerobot is able to process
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
#Nothing beyond this point is AI-generated
#Evaluation copied from the maniskill docs and changed to fit lerobot smolvla

env_id = "PickCube-v1"
num_eval_envs = 64
env_kwargs = dict(obs_mode="rgb") # modify your env_kwargs here

def evaluate(policy):
    
    eval_envs = gym.make(
        "PickCube-v1", 
        num_envs=num_eval_envs, 
        reconfiguration_freq=1, 
        max_episode_steps = 100,
        **env_kwargs, 
        render_mode = "rgb_array", 
        # the default for maniskill is panda with 9 dof, so we need the env to match that.
        # "pd_ee_delta_pose" is a control mode with 9 dof, which is what we want
        control_mode = "pd_ee_delta_pose") 
    # add any other wrappers here
    eval_envs = ManiSkillVectorEnv(eval_envs, ignore_terminations=True, record_metrics=True)

    policy.reset()
    policy.eval()
    # evaluation loop, which will record metrics for complete episodes only
    obs, _ = eval_envs.reset(seed=0)
    eval_metrics = defaultdict(list)

    # we define the task as exactly the same as for the training
    task = "Pick up cube"

    done = None
    for _ in range(200):
        obs = gym_to_lerobot_obs(obs, task, device = device)

        with torch.inference_mode():
            obs = preprocess(obs)
            action = policy.select_action(obs)
            action = postprocess(action)

        if action.ndim == 1:
            action = action.unsqueeze(0)
        gym_action = action.cpu().numpy()
        obs, rew, terminated, truncated, info = eval_envs.step(gym_action)
        # note as there are no partial resets, truncated is True for all environments at the same time

        if truncated.any():
            policy.reset()
            for k, v in info["final_info"]["episode"].items():
                eval_metrics[k].append(v.float())

    eval_envs.close()

    #We log the end and once successes for inspection
    once = torch.cat([x.flatten() for x in eval_metrics["success_once"]]).float()
    end = torch.cat([x.flatten() for x in eval_metrics["success_at_end"]]).float()
    return once.mean().item(), end.mean().item() 

# training with evaluation loop
BATCH_COUNTER = 200
LR_AW = 1e-4
#lr_lion = 2e-5 #documentation suggests that LION should be used with a lower learning rate than AdamW
WEIGHT_DECAY = 0.01
WARMUP_LENGTH = 1000

#perhaps this should be a class so we can store the different statistics inside the object?
def train(opt, opt_mode, loss_mode, policy, nEpoch = 1, dataset = dataset, batch_size = 210):
    #we need learning rate scheduler to avoid gradient explosion when training
    # this scheduler starts low and linearly increases until it hits end_factor and then keeps the same learning rate. 
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor = 0.01, end_factor = 1.0, total_iters = WARMUP_LENGTH
    )

    step_scheduler = torch.optim.lr_scheduler.StepLR(
        opt, step_size = 1000, gamma = 0.2
    )

    data_loader = DataLoader(dataset, batch_size = batch_size, shuffle = True) 

    batch_loss = []
    epoch_loss = []
    once_evaluation_success = []
    end_evaluation_success = []
    eval_steps = []
    highest_eval = 0

    policy.train()

    print("BEGINNING TRAINING \n----------------------------------------------------------------------")
    start_time = time.perf_counter()
    for iEpoch in range(nEpoch):
        tot_loss = 0
        tot_part_batch = 0
        for ibatch, batch in enumerate(data_loader):

            opt.zero_grad(set_to_none = True)

            batch = preprocess(batch)

            loss, info = forward_with_loss(policy, batch, loss_mode=loss_mode)
            #if loss_mode == "huber" else loss, info = policy.forward(batch) #debugging

            loss.backward()

            #clipping ensures that gradients in the model do not blow up by clipping them if above 10 as set here
            torch.nn.utils.clip_grad_norm_(params_to_update, max_norm=10.0) #10 is the default for smolVLA
            opt.step()
            
            #we step the scheduler based on the training loss since we don't have any validation loss
            warmup_scheduler.step() 

            #We use the step scheduler if the warmup phase is over. 
            if (len(batch_loss) > WARMUP_LENGTH):
                step_scheduler.step()

            #for comparison between losses we need the evaluation metric to be the same
            #run evlatuation metric without autograd in order to save GPU memory
            with torch.no_grad():
                metric_loss, info = policy.forward(batch)
                
                tot_loss += metric_loss.item()
                tot_part_batch += metric_loss.item()
                batch_loss.append(metric_loss.item())

            if (ibatch + 1) % BATCH_COUNTER == 0: 
                print(f"epoch {iEpoch + 1}/{nEpoch}, batch {ibatch + 1}/{len(data_loader)}")
                print(f"average loss for the past {BATCH_COUNTER} batches: {tot_part_batch / BATCH_COUNTER}")
                
                opt.zero_grad(set_to_none = True)
                torch.cuda.empty_cache()
                once, end = evaluate(policy)
                once_evaluation_success.append(once); end_evaluation_success.append(end)
                eval_steps.append(len(batch_loss))
                torch.cuda.empty_cache()
                policy.train()
                print(f"evaluation perfomance was: {once}")

                end_time = time.perf_counter()
                elapsed = end_time - start_time 
                total_batches = (len(data_loader) * nEpoch)
                completed_batches = (iEpoch * len(data_loader)) + (ibatch + 1)
                progress = completed_batches / total_batches
                total_estimated_time = elapsed / progress
                remaining_time = total_estimated_time - elapsed
                print(f"expected time to finish training: {(remaining_time / 60):.2f} | {(total_estimated_time / 60):.2f} minutes")

                if once > highest_eval:
                    highest_eval = once
                    torch.save(policy.state_dict(), f"/home/alfbe/checkpoints/epoch_{iEpoch}_batch_{ibatch}_o_{once:.3f}_version_1")

                tot_part_batch = 0

        epoch_loss.append(tot_loss)

        print(f"Epoch {iEpoch + 1} had loss {tot_loss/len(data_loader)}")

    return (batch_loss, epoch_loss, once_evaluation_success, end_evaluation_success, eval_steps)

nEpoch = 8
batchSize = 190

policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base", config = cfg).to(device)

#we need to load in the parameters for the specific model
params_to_update = []
for name, param in policy.named_parameters():
    if param.requires_grad: 
            params_to_update.append(param)

opt = torch.optim.AdamW(params_to_update, lr = LR_AW, weight_decay = WEIGHT_DECAY)

batch_loss, epoch_loss, once_evaluation_success, end_evaluation_success, eval_steps = train(opt, opt_mode = "aw", loss_mode = "huber", policy = policy, nEpoch = nEpoch, dataset = dataset, batch_size = batchSize)


df_values  = pd.DataFrame({
    "loss": batch_loss,
    })

eval_values = pd.DataFrame({
    "steps": eval_steps,
    "once_evaluation": once_evaluation_success,
    "end_evaluation": end_evaluation_success
})

df_values.to_csv(f"/home/alfbe/loss_data/loss_values_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv", index=False)
eval_values.to_csv(f"/home/alfbe/loss_data/eval_values_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv", index=False)
