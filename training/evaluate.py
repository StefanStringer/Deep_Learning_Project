import json
from pathlib import Path
from collections import defaultdict

from scipy import stats
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from training.dataset import MultiTaskDataset
from training.model import miniVLA

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "miniVLA_d256_episodes2000_seed42_tasks_pick_red_pick_blue"
D_MODEL = 256

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / MODEL_NAME / "best_checkpoint.pt"

OUTPUT_PATH = PROJECT_ROOT / "checkpoints" / MODEL_NAME / "val_metrics.json"

TASKS = [
    "pick_red",
    "pick_blue",
    "push_blue",
    "pick_red_then_push_blue",
    "pick_blue_then_push_blue",
]

BATCH_SIZE = 64

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = MultiTaskDataset(split="val")

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)

    model = miniVLA(
        vocab_size=checkpoint["vocab_size"],
        d_model=D_MODEL,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    stats=defaultdict(
        lambda: {
            "joint_sq_sum": 0.0,
            "joint_count": 0,
            "gripper_bce_sum": 0.0,
            "gripper_correct_count": 0,
            "valid_step_count": 0,
        }
    )

    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device)
            state = batch["state"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            joint_actions_gt = batch["joint_actions"].to(device)
            gripper_actions_gt = batch["gripper_actions"].to(device)
            action_mask = batch["action_mask"].to(device)

            task_ids = batch["task_id"]


            predictions = model(image, state, input_ids, attention_mask)

            # 64, 8
            joint_actions_pred = predictions["joint_actions"]
            # 64, 8, 1 -> 64, 8
            gripper_actions_pred = predictions["gripper_logits"].squeeze(-1)

            joint_sq_error = (joint_actions_pred - joint_actions_gt) ** 2

            gripper_bce_loss = F.binary_cross_entropy_with_logits(
                gripper_actions_pred,
                gripper_actions_gt,
                reduction="none",
            )

            gripper_correct = (
                (gripper_actions_pred >= 0.0) ==
                (gripper_actions_gt >= 0.5)
            ).float()


            for task_id in TASKS:

                indices = [
                    i for i, name in enumerate(task_ids)
                    if name == task_id
                ]

                if not indices:
                    continue

                idx = torch.tensor(indices, device=device)

                task_mask = action_mask[idx]

                task_joint_error = joint_sq_error[idx]
                task_gripper_bce = gripper_bce_loss[idx]
                task_gripper_correct = gripper_correct[idx]

                valid_steps = task_mask.sum().item()

                stats[task_id]["joint_sq_sum"] += (
                    task_joint_error * task_mask.unsqueeze(-1)
                ).sum().item()

                stats[task_id]["joint_count"] += (
                    valid_steps * 7
                )

                stats[task_id]["gripper_bce_sum"] += (
                    task_gripper_bce * task_mask
                ).sum().item()

                stats[task_id]["gripper_correct_count"] += (
                    task_gripper_correct * task_mask
                ).sum().item()

                stats[task_id]["valid_step_count"] += valid_steps
        results = {}
        for task in TASKS:
            s = stats[task]

            joint_mse = s["joint_sq_sum"] / s["joint_count"] if s["joint_count"] > 0 else float("nan")

            gripper_bce = s["gripper_bce_sum"] / s["valid_step_count"] if s["valid_step_count"] > 0 else float("nan")

            gripper_accuracy = s["gripper_correct_count"] / s["valid_step_count"] if s["valid_step_count"] > 0 else float("nan")

            total_loss = joint_mse + gripper_bce

            results[task] = {
                "joint_mse": joint_mse,
                "gripper_bce": gripper_bce,
                "gripper_accuracy": gripper_accuracy,
                "total_loss": total_loss,
            }

            print(f"Task: {task}")
            print(f"  Joint MSE: {joint_mse:.6f}")
            print(f"  Gripper BCE: {gripper_bce:.6f}")
            print(f"  Gripper Accuracy: {gripper_accuracy:.6f}")    
            print(f"  Total Loss: {total_loss:.6f}")

        OUTPUT_PATH.write_text(json.dumps(results, indent=4))
        print(f"Results saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()