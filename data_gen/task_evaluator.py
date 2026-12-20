import torch
from data_gen.asset_resolver import resolve_asset

def check_relation(env, obj, target, relation):

    # 3d align
    if relation == "at":
        distance = torch.linalg.norm(
            obj.pose.p - target.pose.p, dim=1
        )
        return distance < env.goal_thresh

    # xy align
    elif relation == "at_xy":
        distance = torch.linalg.norm(
            obj.pose.p[..., :2] - target.pose.p[..., :2], dim=1
        )
        return (distance<0.05) & (obj.pose.p[..., 2] < 0.025)

    elif relation == "on":
        contact_force= env.scene.get_pairwise_contact_forces(obj, target)
        is_above = obj.pose.p[..., 2] > target.pose.p[..., 2]
        return (contact_force[..., 2] > 0.01) & is_above
    
def check_action(env, action):

    action_type = action["type"]

    if action_type == "grasp":
        obj = resolve_asset(env, action["object"])
        return env.agent.is_grasping(obj)

    elif action_type == "move_held":
        obj = resolve_asset(env, action["object"])

        target_spec= action["target"]
        target = resolve_asset(env, target_spec["reference"])
        relation = target_spec["relation"]

        is_grasping = env.agent.is_grasping(obj)
        is_at_target = check_relation(env, obj, target, relation)   


        return is_grasping & is_at_target

    elif action_type == "release":
        obj = resolve_asset(env, action["object"])
        is_grasping = env.agent.is_grasping(obj)
        return torch.logical_not(is_grasping)

    elif action_type == "push":
        obj = resolve_asset(env, action["object"])

        target_spec= action["target"]
        target = resolve_asset(env, target_spec["reference"])
        relation = target_spec["relation"]

        is_at_target = check_relation(env, obj, target, relation)   

        return is_at_target

    elif action_type == "place":
        obj = resolve_asset(env, action["object"])

        target_spec= action["target"]
        target = resolve_asset(env, target_spec["reference"])
        relation = target_spec["relation"]

        is_on = check_relation(env, obj, target, relation)
        is_released = torch.logical_not(env.agent.is_grasping(obj))
        is_static = obj.is_static(lin_thresh=0.01, ang_thresh=0.01)

        # & instead of and
        return is_on & is_released & is_static

    