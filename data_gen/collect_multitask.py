import os

os.environ.setdefault(
    "VK_ICD_FILENAMES",
    "/usr/share/vulkan/icd.d/nvidia_icd.json"
)

import argparse
from pathlib import Path

import json
import random

import gymnasium as gym
import mani_skill.envs
import sim_env.combined_env

from mani_skill.utils.wrappers.record import RecordEpisode

from data_gen.task_parser import load_task
from data_gen.task_executor import TaskExecutor


TASKS = [
    "pick_red",
    "pick_blue",
    "push_blue",
    "pick_red_then_push_blue",
    "pick_blue_then_push_blue",
]


def collect_task(task_name, args):

    task_spec = load_task(task_name)
    instruction_splits = {
    "train": task_spec["instructions"]["train"],
    "val": task_spec["instructions"]["val"],
    "test": task_spec["instructions"]["test"],
}
    manifest_path = Path(args.output) / "manifest.jsonl"

    output_dir = Path(args.output) / task_name
    output_dir.mkdir(parents=True, exist_ok=True)


    raw_env = gym.make(
        "CombinedEnv-v1",
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend="auto",
        sensor_configs=dict(shader_pack="default"),
    )

    env = RecordEpisode(
        raw_env,
        output_dir=str(output_dir),
        trajectory_name=task_name,
        save_trajectory=True,
        save_video=False,
        save_on_reset=False,
        record_reward=False,
        record_env_state=False,
        source_type="motionplanning",
        source_desc=f"TaskExecutor demonstrations: {task_name}",
        video_fps=20,
    )

    successes = 0
    total_successes = 0
    episode_id = 0
    attempt_counter = 0

    try:

        for instruction_split, instructions in instruction_splits.items():
            successes = 0

            instruction_order = list(range(len(instructions)))
            random.Random(f"{task_name}_{instruction_split}_{args.seed_start}").shuffle(instruction_order)

            target_successes = (len(instructions) if args.num_success is None else min(args.num_success, len(instructions)))

            for attempt in range(args.max_attempts):
                    
                if successes >= target_successes:
                    break

                seed = args.seed_start + attempt_counter
                attempt_counter += 1

                instruction_idx = instruction_order[successes]
                instruction = instructions[instruction_idx]
                    
                executor = None
                reset_done = False
                success = False
                error = None

                try:

                    # reset before creating executor
                    env.reset(seed=seed)
                    reset_done = True

                    executor = TaskExecutor(env, task_spec)

                    # excute json tasks
                    for action_idx in range(len(task_spec["actions"])):

                        before = int(executor.tracker.action_idx[0].item())
                        executor.execute_current_action()
                        after = int(executor.tracker.action_idx[0].item())

                        if after != before + 1:
                            raise RuntimeError(f"Action {action_idx} failed: tracker {before} -> {after}")

                    success = bool(
                        executor.tracker.episode_success[0].item()
                    )

                except Exception as exc:
                    error = exc

                finally:
                    if executor is not None:
                        try:
                            executor.close()
                        except Exception as exc:
                            success = False
                            error = exc

                    if reset_done:
                        env.flush_trajectory(save=success)

                if success:

                    successes += 1
                    print(
                        f"[{task_name}] "
                        f"{successes}/{args.num_success} "
                        f"SUCCESS, seed={seed}"
                    )

                    record = {
                        "task_id": task_name,
                        "episode_id": episode_id,
                        "trajectory_file": f"{task_name}/{task_name}.h5",
                        "seed": seed,
                        "trajectory_key": f"traj_{episode_id}",
                        "instruction_id": f"{task_name}_{instruction_split}_{instruction_idx + 1:04d}",
                        "instruction": instruction,
                        "split": instruction_split,
                    }
                    with open(manifest_path, "a") as f:
                        f.write(json.dumps(record) + "\n")


                    episode_id += 1
                    total_successes += 1

                else:

                    print(
                        f"[{task_name}] REJECTED "
                        f"| seed={seed} "
                        f"| {type(error).__name__}: {error}"
                    )
            if successes < target_successes:
                raise RuntimeError(
                    f"[{task_name}] "
                    f"Only collected {successes}/{target_successes} "
                    f"successful episodes for split {instruction_split}"
                )

    finally:
        env.close()

    print(
        f"\n[{task_name}] "
        f"Collected {total_successes} successful episodes for task {task_name}"
    )



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--num-success", type=int, default=None)
    parser.add_argument("--max-attempts",type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=1000)

    parser.add_argument("--output", default="data/multitask_raw_v1")

    args = parser.parse_args()

    for task_name in TASKS:
        collect_task(task_name, args)

if __name__ == "__main__":
    main()