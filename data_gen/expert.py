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
        # calculate push vector and distance
        task=self.task

        obj_p = np.array(obj.pose.sp.p, dtype=np.float32).copy()
        goal_p = np.array(goal.pose.sp.p, dtype=np.float32).copy()

        push_vector = goal_p[:2] - obj_p[:2]
        distance = np.linalg.norm(push_vector)

        if distance < 1e-6:
            raise ValueError("Object is already at the goal position.")

        push_vector /= distance

        tcp__q = task.agent.tcp.pose.sp.q

        # tcp local z axis to obj
        approaching = np.array(
            [push_vector[0], push_vector[1], 0],
            dtype=np.float32,
        )

        # tcp local y axis
        closing = np.array([approaching[1], -approaching[0], 0], dtype=np.float32)

        # approach
        approach_distance = 0.05
        tcp_q = task.agent.tcp.pose.sp.q

        reach_p = obj_p.copy()
        reach_p[:2] -= push_vector * approach_distance

        reach_pose = sapien.Pose(
            p=reach_p,
            q=task.agent.tcp.pose.sp.q
        )

        self.planner.close_gripper()

        approach_res = self.planner.move_to_pose_with_screw(reach_pose)
        print("Approach result:", approach_res)


        if isinstance(approach_res, (int, np.integer)) and approach_res == -1:
            raise RuntimeError("Failed to reach the approach pose.")

        # get new pose after appoaching
        obj_after_approach = obj.pose.sp.p.copy()
        tcp_after_approach = self.task.agent.tcp.pose.sp.p.copy()

        tcp_p = np.array(tcp_after_approach, dtype=np.float32).copy()

        tcp_offset = tcp_p - obj_after_approach
        goal_obj_p = obj_after_approach.copy()
        goal_obj_p[:2] = goal_p[:2]

        # desired tcp position is goal position + offset
        goal_tcp_p = goal_obj_p + tcp_offset

        goal_pose = sapien.Pose(p=goal_tcp_p, q=task.agent.tcp.pose.sp.q)
        res = self.planner.move_to_pose_with_screw(goal_pose)

        if isinstance(res, (int, np.integer)) and res == -1:
            raise RuntimeError("Failed to reach the goal pose.")

        return res