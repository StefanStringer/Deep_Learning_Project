from typing import Any, Union

import numpy as np
import sapien
import torch

from mani_skill.envs.tasks import PickCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env


@register_env("CombinedEnv-v1", max_episode_steps=400)
class CombinedEnv(PickCubeEnv):

    def _load_scene(self, options: dict):
        super()._load_scene(options)

        self.push_cube=actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[0,0,1,1],
            name= "push_cube",  
            initial_pose= sapien.Pose([-0.05, 0.05, 0.02]),
        )

        # we also add in red/white target to visualize where we want the cube to be pushed to
        # we specify add_collisions=False as we only use this as a visual for videos and do not want it to affect the actual physics
        # we finally specify the body_type to be "kinematic" so that the object stays in place
        self.push_goal = actors.build_red_white_target(
            self.scene,
            radius=0.05,
            thickness=1e-5,
            name="goal_region",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0.1, 0.05, 1e-3]),
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)

        # rest the addtional cube
        self.push_cube.set_pose(sapien.Pose([-0.05, 0.05, 0.02]))

        if not hasattr(self, "_pick_done"):
            self._pick_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pick_done[env_idx] = False

        if not hasattr(self, "_wrong_order"):
            self._wrong_order = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._wrong_order[env_idx] = False

    def evaluate(self):
        pick_info = super().evaluate()
        pick_success = pick_info["success"]
        self._pick_done|= pick_success

        # xy distance
        # [num_evn,3]
        # !must use torch, it is on gpu
        push_distance = torch.linalg.norm(self.push_cube.pose.p[..., :2] - self.push_goal.pose.p[..., :2], axis=1)

        # in distance and on the table
        push_success = (push_distance < 0.05) & (self.push_cube.pose.p[..., 2] < 0.025)

        return {
            **pick_info,
            "pick_success": pick_success,
            "pick_done": self._pick_done.clone(),
            "push_success": push_success,
        }