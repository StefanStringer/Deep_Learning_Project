import json
from pathlib import Path

task_dir = Path(__file__).resolve().parent.parent / "tasks"

def load_task(task_name: str):
    task_path = task_dir / f"{task_name}.json"
    with open(task_path, "r") as f:
        task = json.load(f)
    return task