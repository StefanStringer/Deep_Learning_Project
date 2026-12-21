import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, WeightedRandomSampler

from training.dataset import MultiTaskDataset, ACTION_HORIZON, build_episode_index, load_records, group_episodes
from training.model import miniVLA

from collections import Counter

class Trainer:
    def __init__(
            self, 
            model, 
            dataset, 
            batch_size=32, 
            lr=1e-4, 
            weight_decay=1e-4, 
            device="cuda",
            val_dataset=None):
        self.model = model.to(device)
        self.dataset = dataset
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.val_dataset = val_dataset
        self.device = device

        # dataset balancing: compute weights for each episode based on the number of samples in that episode
        task_episode_counts = Counter(episode["task_id"] for episode in dataset.episode)
        num_tasks =  len(task_episode_counts)
        weights = [
            1.0/(num_tasks * task_episode_counts[dataset.episode[episode_idx]["task_id"]] * dataset.episode[episode_idx]["length"])
            for episode_idx, _ in dataset.sample
        ]
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(dataset),
            replacement=True
        )
        # loaders
        self.dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
        self.val_dataloader = None
        if self.val_dataset is not None:
            self.val_dataloader = DataLoader(self.val_dataset, batch_size=batch_size, shuffle=False)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

    def compute_loss(
            self, 
            predictions, 
            batch):
        # joint_actions	[B,8,7] gripper_logits	[B,8] 
        # joint_actions	[B,8,7] gripper_actions	[B,8] action_mask	[B,8]
        joint_predictions = predictions["joint_actions"]  # [B,8,7]
        gripper_predictions = predictions["gripper_logits"]  # [B,8]
        joint_targets = batch["joint_actions"]  # [B,8,7]
        gripper_targets = batch["gripper_actions"]  # [B,8]
        valid_mask = batch["action_mask"]  # [B,8]  
        joint_regression_loss = F.mse_loss(joint_predictions, joint_targets, reduction="none") #[B,8,7]
        joint_mask = valid_mask.unsqueeze(-1)
        joint_mask = joint_mask.to(joint_regression_loss.dtype)

        joint_loss = (
            (joint_regression_loss * joint_mask).sum() / (joint_mask.sum()*7).clamp(min=1.0)
        )
        gripper_binary_loss = F.binary_cross_entropy_with_logits(gripper_predictions, gripper_targets, reduction="none") #[B,8]
        gripper_mask = valid_mask.to(gripper_binary_loss.dtype)
        gripper_loss = (gripper_binary_loss * gripper_mask).sum()/(gripper_mask.sum().clamp(min=1.0))

        total_loss = joint_loss + gripper_loss
        # return total_loss, joint_loss.item(), gripper_loss.item()
        return total_loss, joint_loss.detach(), gripper_loss.detach()
    
    def train_epoch(self):
        self.model.train()
        epoch_loss = torch.zeros((), device=self.device)

        for batch in self.dataloader:
            image = batch["image"]
            state = batch["state"]
            instruction = batch["input_ids"]
            attention_mask = batch["attention_mask"]

            # targets
            joint_targets = batch["joint_actions"]
            gripper_targets = batch["gripper_actions"]
            valid_mask = batch["action_mask"]

            image = image.to(self.device)
            state = state.to(self.device)
            instruction = instruction.to(self.device)
            attention_mask = attention_mask.to(self.device)

            # to gpu
            joint_targets = joint_targets.to(self.device)
            gripper_targets = gripper_targets.to(self.device)
            valid_mask = valid_mask.to(self.device)
            loss_batch = {
                "joint_actions": joint_targets,
                "gripper_actions": gripper_targets,
                "action_mask": valid_mask
            }

            self.optimizer.zero_grad()

            predictions = self.model(image, state, instruction, attention_mask)

            total_loss, joint_loss, gripper_loss = self.compute_loss(predictions, loss_batch)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            epoch_loss += total_loss.item()
            

        return (epoch_loss / len(self.dataloader)).item()

    def validate(self):

        if self.val_dataloader is None:
            return None

        self.model.eval()
        val_loss_sum = 0.0
        valid_timestep_sum = 0
        with torch.no_grad():
            for batch in self.val_dataloader:
                image = batch["image"]
                state = batch["state"]
                instruction = batch["input_ids"]
                attention_mask = batch["attention_mask"]

                # targets
                joint_targets = batch["joint_actions"]
                gripper_targets = batch["gripper_actions"]
                valid_mask = batch["action_mask"]

                image = image.to(self.device)
                state = state.to(self.device)
                instruction = instruction.to(self.device)
                attention_mask = attention_mask.to(self.device)

                # to gpu
                joint_targets = joint_targets.to(self.device)
                gripper_targets = gripper_targets.to(self.device)
                valid_mask = valid_mask.to(self.device)
                loss_batch = {
                    "joint_actions": joint_targets,
                    "gripper_actions": gripper_targets,
                    "action_mask": valid_mask
                }

                predictions = self.model(image, state, instruction, attention_mask)

                total_loss, joint_loss, gripper_loss = self.compute_loss(predictions, loss_batch)
                batch_valid_count = (valid_mask > 0).sum().item()
                # accumulate loss weighted by the number of valid timesteps in the batch
                val_loss_sum += total_loss.item() * batch_valid_count
                valid_timestep_sum += batch_valid_count

        return val_loss_sum / max(valid_timestep_sum, 1)