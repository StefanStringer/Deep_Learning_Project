from data_gen.expert import Expert
from data_gen.task_tracker import TaskTracker
from data_gen.asset_resolver import resolve_asset

import sapien

class TaskExecutor:
    
    def __init__(self, env, task_spec, expert=None):
        self.env = env
        self.task_spec = task_spec
        self.task = env.unwrapped
        self.num_envs = self.task.num_envs
        self.actions = task_spec["actions"]

        self.expert = expert if expert is not None else Expert(env)
        self.last_motion_result = None

        self.tracker = TaskTracker(self.task, task_spec)

    def close(self):
        self.expert.close()

    def _execute_grasp(self, action):
        obj = resolve_asset(self.task, action["object"])

        return self.expert.grasp(obj)

    def _execute_move_held(self, action):
        obj = resolve_asset(self.task, action["object"])

        target_spec = action["target"]
        target = resolve_asset(self.task, target_spec["reference"])

        relation = target_spec["relation"]
        # check if it is grasped now
        if not self.task.agent.is_grasping(obj).all():
            raise RuntimeError(f"Cannot move {obj.name} because it is not grasped.")
        self.last_motion_result = None

        obj_pose = obj.pose.sp
        tcp_post=self.task.agent.tcp.pose.sp
        target_pose = target.pose.sp
        goal_obj_pose = None

        # calculate desired pose based on relation
        if relation == "at":
            goal_obj_pose = sapien.Pose(target_pose.p, obj_pose.q)

        elif relation == "at_xy":
            goal_p=obj_pose.p.copy()
            goal_p[:2] = target_pose.p[:2]
            goal_obj_pose = sapien.Pose(goal_p, obj_pose.q)

        # transformation
        obj_to_tcp = obj_pose.inv() * tcp_post

        goal_tcp_pose = goal_obj_pose * obj_to_tcp

        # execute move

        self.last_motion_result = self.expert.move_to_pose(goal_tcp_pose)
        print("Move held result:", self.last_motion_result)
        return self.last_motion_result


    def _execute_release(self, action):
        obj = resolve_asset(self.task, action["object"])
        if not self.task.agent.is_grasping(obj).all():
            raise RuntimeError(f"Cannot release {obj.name} because it is not grasped.")

        # open gripper
        self.last_motion_result = self.expert.release()
        return self.last_motion_result

    def _execute_push(self, action):
        obj = resolve_asset(self.task, action["object"])

        target_spec = action["target"]
        target = resolve_asset(self.task, target_spec["reference"])

        # open gripper
        self.last_motion_result = self.expert.push_to_goal(obj, target)
        return self.last_motion_result

    def execute_current_action(self):
        current_idx = int(self.tracker.action_idx[0].item())
        if current_idx >= len(self.actions):
            return self.tracker.update()

        action = self.actions[current_idx]
        action_type = action["type"]

        if action_type == "grasp":
            self._execute_grasp(action)
        elif action_type == "move_held":
            self._execute_move_held(action)
        elif action_type == "release":
            self._execute_release(action)
        elif action_type == "push":
            self._execute_push(action)

        return self.tracker.update()

    