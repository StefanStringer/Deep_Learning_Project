from typing import Any, Union

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks import PickCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose

from mani_skill.envs.utils import randomization

@register_env("CombinedEnv-v1", max_episode_steps=400)
class CombinedEnv(PickCubeEnv):

    def _load_scene(self, options: dict):
        super()._load_scene(options)

        # set goal visible.
        self._hidden_objects.remove(self.goal_site)


        # rename the cube and goal 
        self.red_cube = self. cube
        self.green_sphere = self.goal_site



        self.blue_cube=actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[0,0,1,1],
            name= "blue_cube",  
            initial_pose= sapien.Pose([-0.05, 0.05, 0.02]),
        )

        # we also add in red/white target to visualize where we want the cube to be pushed to
        # we specify add_collisions=False as we only use this as a visual for videos and do not want it to affect the actual physics
        # we finally specify the body_type to be "kinematic" so that the object stays in place
        self.target_ring = actors.build_red_white_target(
            self.scene,
            radius=0.05,
            thickness=1e-5,
            name="target_ring",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0.1, 0.05, 1e-3]),
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)

        # rest the addtional cube
        with torch.device(self.device):
            b = len(env_idx)

            # blue_xyz = torch.tensor([-0.05, 0.05, 0.02]).expand(b, 3)

            # self.blue_cube.set_pose(Pose.create_from_pq(blue_xyz, torch.tensor([1, 0, 0, 0])))

            # # reset the target ring
            # target_ring_xyz = torch.tensor([0.1, 0.05, 1e-3]).expand(b, 3)
            # self.target_ring.set_pose(Pose.create_from_pq(p=target_ring_xyz, q=euler2quat(0, np.pi /2, 0)))


            # offical sampler
            sampler = randomization.UniformPlacementSampler(
                bounds=[[-0.1, -0.1], [0.1, 0.1]],
                batch_size=b,
                device=self.device,
            )

            radius = torch.linalg.norm(torch.tensor([0.02, 0.02])) + 0.001

            red_xy = sampler.sample(radius, 100)
            blue_xy = sampler.sample(radius, 100)

            red_xyz = torch.zeros((b, 3))
            red_xyz[:, :2] = red_xy
            red_xyz[:, 2] = 0.02

            blue_xyz = torch.zeros((b, 3))
            blue_xyz[:, :2] = blue_xy
            blue_xyz[:, 2] = 0.02

            self.cube.set_pose(
                Pose.create_from_pq(red_xyz, self.cube.pose.q)
            )

            self.blue_cube.set_pose(
                Pose.create_from_pq(
                    blue_xyz,
                    torch.tensor([1, 0, 0, 0])
                )
            )

            target_ring_xyz = blue_xyz + torch.tensor([0.15, 0, 0])
            target_ring_xyz[:, 2] = 1e-3

            self.target_ring.set_pose(
                Pose.create_from_pq(
                    p=target_ring_xyz,
                    q=euler2quat(0, np.pi / 2, 0)
                )
            )

            # if not hasattr(self, "_pick_done"):
            #     self._pick_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            # self._pick_done[env_idx] = False

            # if not hasattr(self, "_wrong_order"):
            #     self._wrong_order = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            # self._wrong_order[env_idx] = False

    def evaluate(self):
        info = super().evaluate()

        # xy distance
        # [num_evn,3]
        # !must use torch, it is on gpu
        push_distance = torch.linalg.norm(self.blue_cube.pose.p[..., :2] - self.target_ring.pose.p[..., :2], dim=1)

        # in distance and on the table
        blue_at_ring = (push_distance < 0.05) & (self.blue_cube.pose.p[..., 2] < 0.025)

        return {
            **info,
            "blue_at_ring": blue_at_ring,
            "red_at_sphere": info["is_obj_placed"],
        }