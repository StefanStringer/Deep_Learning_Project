import os, subprocess
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"

tasks = {"PickCube-v1": "Pick up the cube and move it to the goal",
              "PushCube-v1": "Push the cube to the target",
              "PullCube-v1": "Pull the cube to the target",
              }
base = "/home/alfbe/vla_pipeline"


"""
for env_id, task in tasks.items():
  subprocess.run(["python", "-m", "mani_skill.utils.download_demo", env_id, "-o", f"{base}/demos"], check = True)

  subprocess.run(["python", "-m", "mani_skill.trajectory.replay_trajectory",
                    "--traj-path", f"{base}/demos/{env_id}/motionplanning/trajectory.h5",
                    "--use-first-env-state", "-b", "physx_cpu",
                    "-c", "pd_ee_delta_pose", "-o", "rgb", "--save-traj"], check = True)

  subprocess.run(["python", f"{base}/convert_goal.py",
                    "--traj-path", f"{base}/demos/{env_id}/motionplanning/trajectory.rgb.pd_ee_delta_pose.physx_cpu.h5",
                    "--output-dir", f"{base}/lerobot_{env_id}/",
                    "--task-name", task, "--fps", "20",
                    "--image-size", "256x256", "--robot-type", "panda"], check = True)
"""

envs = list(tasks)
aggregate_datasets(
    repo_ids=[f"local/{e}" for e in envs],
    roots=[Path(f"{base}/lerobot_{e}") for e in envs],
    aggr_repo_id="local/cubes_combined",
    aggr_root=Path(f"{base}/lerobot_combined"),
)

ds = LeRobotDataset("local/cubes_combined", root=f"{base}/lerobot_combined")
print(ds.num_episodes, ds.meta.tasks.index.tolist(), ds[0]["observation.state"].shape)
# expect ~3000 episodes, your three prompts, torch.Size([12])