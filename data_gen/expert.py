from mani_skill.examples.motionplanning.panda.motionplanner import \
    PandaArmMotionPlanningSolver
import numpy as np
import sapien

from mani_skill.envs.tasks import PickCubeEnv
from mani_skill.examples.motionplanning.panda.motionplanner import \
    PandaArmMotionPlanningSolver
from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb, get_actor_obb)

class Expert:
    def __init__(self, env):
        self.env = env
        self.task = env.unwrapped

        self.planner = PandaArmMotionPlanningSolver(
            env=self.env,
            debug=False,
            vis=False,
            base_pose=self.task.agent.robot.pose,
            visualize_target_grasp_pose=False,
        )

    def close(self):
        self.planner.close()

    def grasp(self, obj):
        FINGER_LENGTH = 0.025
        task = self.task

        # retrieves the object oriented bounding box (trimesh box object)
        obb = get_actor_obb(obj)

        approaching = np.array([0, 0, -1])
        # get transformation matrix of the tcp pose, is default batched and on torch
        target_closing = task.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
        # we can build a simple grasp pose using this information for Panda
        grasp_info = compute_grasp_info_by_obb(
            obb,
            approaching=approaching,
            target_closing=target_closing,
            depth=FINGER_LENGTH,
        )
        closing, center = grasp_info["closing"], grasp_info["center"]
        grasp_pose = task.agent.build_grasp_pose(approaching, closing, obj.pose.sp.p)
        # save pose
        self.grasp_pose = grasp_pose

        # -------------------------------------------------------------------------- #
        # Reach
        # -------------------------------------------------------------------------- #
        reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05])
        self.planner.move_to_pose_with_screw(reach_pose)

        # -------------------------------------------------------------------------- #
        # Grasp
        # -------------------------------------------------------------------------- #
        self.planner.move_to_pose_with_screw(grasp_pose)
        self.planner.close_gripper()

    def move_to_pose(self, goal_pose):
        # -------------------------------------------------------------------------- #
        # Move to goal pose
        # -------------------------------------------------------------------------- #
        # goal_pose = sapien.Pose(task.goal_site.pose.sp.p, goal.q)
        res = self.planner.move_to_pose_with_screw(goal_pose)

        return res

    def release(self):
        res = self.planner.open_gripper()
        return res

    def push_to_goal(self, obj, goal):
        FINGER_LENGTH = 0.025
        task = self.task
        self.planner.close_gripper()
        reach_pose = sapien.Pose(p=obj.pose.sp.p + np.array([-0.05, 0, 0]), q=task.agent.tcp.pose.sp.q)
        self.planner.move_to_pose_with_screw(reach_pose)

        # -------------------------------------------------------------------------- #
        # Move to goal pose
        # -------------------------------------------------------------------------- #
        goal_pose = sapien.Pose(p=goal.pose.sp.p + np.array([-0.12, 0, 0]),q=task.agent.tcp.pose.sp.q)
        res = self.planner.move_to_pose_with_screw(goal_pose)

        return res