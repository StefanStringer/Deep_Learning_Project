import torch
from data_gen.task_evaluator import check_action, check_relation

class TaskTracker:
    def __init__(self, env, task_spec):
        self.env = env
        self.actions = task_spec["actions"]

        self.num_envs = env.num_envs
        self.device = env.device
        self.num_actions = len(self.actions)

        self.action_idx=torch.zeros(
            self.num_envs,
            dtype=torch.long, 
            device=self.device
            )

        self.action_success=torch.zeros(
            (self.num_envs, self.num_actions),
            dtype=torch.bool, 
            device=self.device
            )

        self.episode_success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)


        if self.num_actions == 0:
            self.episode_success[:] = True

    def reset(self, env_idx=None):
        if env_idx is None:
            env_idx = torch.arange(self.num_envs, device=self.device)

        self.action_idx[env_idx] = 0
        self.action_success[env_idx] = False
        self.episode_success[env_idx] = (self.num_actions == 0)

    def update(self):
        # snapshot current action index and success
        current_action_idx = self.action_idx.clone()
        was_successful = self.action_success.clone()

        for idx, action in enumerate(self.actions):

            active=((current_action_idx == idx) & (~self.episode_success))

            if not active.any():
                continue
            result = check_action(self.env, action)
            result = torch.as_tensor(result,dtype=torch.bool, device=self.device).reshape(-1)
            assert result.numel() == self.num_envs
            advance = active & result

            self.action_success[advance, idx] = True
            self.action_idx[advance] += 1

        # all success
        self.episode_success = (self.action_idx>=self.num_actions) & self.action_success.all(dim=1)              

        if self.num_actions ==0:
            progress=torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        else:
            progress = self.action_idx.to(torch.float32) / self.num_actions

        return{
            "action_index": self.action_idx.clone(),
            "action_completed": self.action_success.clone(),
            "progress": progress.clone(),
            "success": self.episode_success.clone()
        }