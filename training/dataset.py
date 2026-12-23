from pathlib import Path
import json
import random
import h5py
import numpy as np
import torch

from collections import defaultdict

from torch.utils.data import Dataset
from tokenizers import Tokenizer

import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data" / "multitask_raw_v1"

MANIFEST_PATH = DATA_ROOT / "manifest.jsonl"

TOKENIZER_PATH = Path(__file__).parent / "tokenizer.json"

ACTION_STATS_PATH = Path(__file__).parent / "action_stats.json"

ACTION_HORIZON = 8

def load_records(split="train"):
    records = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            if record.get("split") == split:
                records.append(record)

    return records

def group_episodes(records):
    by_file = defaultdict(list)
    for record in records:
        by_file[record["trajectory_file"]].append(record)
    return by_file

def build_episode_index(records):
    grouped = group_episodes(records)

    episode = []
    sample = []

    for trajectory_file, records in grouped.items():
        path = DATA_ROOT / trajectory_file
        with h5py.File(path, "r") as f:
            for record in records:
                trajectory_key = record["trajectory_key"]
                group = f[trajectory_key]

                length = group["actions"].shape[0]
                episode_idx = len(episode)

                episode.append({
                    "task_id": record["task_id"],
                    "trajectory_file": trajectory_file,
                    "trajectory_key": trajectory_key,
                    "length": length,
                    "instruction": record["instruction"],
                })

                sample.extend(
                    (episode_idx, t) for t in range(length)
                )

    return episode, sample


"""
traj_0/
├── actions
├── obs/
│   ├── agent/
│   │   ├── qpos
│   │   └── qvel
│   ├── extra/
│   └── sensor_data/
├── success
├── terminated
└── truncated
"""
class MultiTaskDataset(Dataset):
    def __init__(self, split="train", episodes_per_task=None, task_name_list=None, seed=42):
        super().__init__()

        self._h5_files = {}
        self.split = split

        self.records = load_records(split=split)

        if episodes_per_task is not None:
            records_by_task = defaultdict(list)

            if task_name_list is not None:
                self.records = [record for record in self.records if record["task_id"] in task_name_list]

            for record in self.records:
                records_by_task[record["task_id"]].append(record)
                rng = random.Random(seed)
                selected_records = []

                for task_id in sorted(records_by_task):
                    task_records = list(records_by_task[task_id])

                    rng.shuffle(task_records)

                    selected_records.extend(task_records[:episodes_per_task])
                self.records = selected_records

        self.episode, self.sample = build_episode_index(self.records)

        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

        with open(ACTION_STATS_PATH, "r", encoding="utf-8") as f:
            action_stats = json.load(f)
            # :7, leaving gripper
            self.action_mean = torch.tensor(action_stats["mean"][:7], dtype=torch.float32)
            self.action_std = torch.tensor(action_stats["std"][:7], dtype=torch.float32)

    def __len__(self):
        return len(self.sample)

    def __getitem__(self, idx):
        episode_idx, timestep = self.sample[idx]
        episode_info = self.episode[episode_idx]

        trajectory_file = episode_info["trajectory_file"]
        trajectory_key = episode_info["trajectory_key"]


        path = DATA_ROOT / trajectory_file

        if trajectory_file not in self._h5_files:
            self._h5_files[trajectory_file] = h5py.File(path, "r")
        group = self._h5_files[trajectory_file][trajectory_key]
        
        with h5py.File(path, "r") as f:
            group = f[trajectory_key]

            obs_agent_qpos = torch.tensor(group["obs"]["agent"]["qpos"][timestep], dtype=torch.float32)
            obs_agent_qvel = torch.tensor(group["obs"]["agent"]["qvel"][timestep], dtype=torch.float32)
            state = torch.cat([obs_agent_qpos, obs_agent_qvel], dim=0)
            # 128,128,3 -> 3,128,128, normalize to 0,1
            rgb = torch.tensor(group["obs"]["sensor_data"]["base_camera"]["rgb"][timestep], dtype=torch.float32).permute(2, 0, 1) / 255.0
            action = torch.tensor(group["actions"][timestep:timestep + ACTION_HORIZON], dtype=torch.float32)
            # the first 7
            joint_actions = action[:, :7]
            # the last 1
            gripper_actions = action[:, 7]
            # gripper_actions: -1 -> 1, 1- >1
            gripper_actions = (gripper_actions + 1) / 2
            # normalize joint action
            action_normalized = (joint_actions - self.action_mean) / self.action_std
            valid_lenth = min(ACTION_HORIZON, episode_info["length"] - timestep)
            pad_lenth = ACTION_HORIZON - valid_lenth
            action_normalized = F.pad(action_normalized, (0, 0, 0, pad_lenth), value=0.0)
            gripper_actions = F.pad(gripper_actions, (0, pad_lenth), value=0.0)
            action_mask = torch.zeros(ACTION_HORIZON, dtype=torch.float32)
            action_mask[:valid_lenth] = 1.0


        instruction_text = episode_info["instruction"]
        instruction_encoding = self.tokenizer.encode(instruction_text)
        input_ids = instruction_encoding.ids
        attention_mask = instruction_encoding.attention_mask

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "state": state,
            "image": rgb,
            "joint_actions": action_normalized,
            "gripper_actions": gripper_actions,
            "action_mask": action_mask,
            "task_id": episode_info["task_id"],
        }