import torch

from pathlib import Path
from tokenizers import Tokenizer

from training.dataset import MultiTaskDataset
from training.model import miniVLA
from training.trainer import Trainer

import csv
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = PROJECT_ROOT / "training" / "tokenizer.json"


EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 1e-4

D_MODELS = [64, 128, 256] # model scale
EPISODES_PER_TASK = 2000
SEED = 42

TASK_NAME_LIST = [
    "pick_red",
    "pick_blue",
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # only scale for training.
    train_dataset = MultiTaskDataset(split="train", episodes_per_task=EPISODES_PER_TASK, task_name_list=TASK_NAME_LIST, seed=SEED)
    val_dataset = MultiTaskDataset(split="val", task_name_list=TASK_NAME_LIST, seed=SEED)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    vocab_size = tokenizer.get_vocab_size()

    task_name_list = TASK_NAME_LIST if TASK_NAME_LIST else None
    

    for d_model in D_MODELS:
        print(f"Training miniVLA with d_model={d_model}")
        RUN_NAME = f"miniVLA_d{d_model}_episodes{EPISODES_PER_TASK}_seed{SEED}"
        if task_name_list:
            task_str = "_".join(task_name_list)
            RUN_NAME += f"_tasks_{task_str}"
        CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / RUN_NAME
        

        model = miniVLA(vocab_size=vocab_size, d_model=d_model)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters in the model: {total_params}")

        trainer = Trainer(
            model=model,
            dataset=train_dataset,
            val_dataset=val_dataset,
            batch_size=BATCH_SIZE,
            lr=LEARNING_RATE,
            device=device,
            weight_decay=1e-4,
        )

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        
        HISTORY_CSV_PATH = CHECKPOINT_DIR / "training_history.csv"
        with open(HISTORY_CSV_PATH, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["epoch", "train_loss", "val_loss", "epoch_time"])

        best_val_loss = float("inf")

        for epoch in range(EPOCHS):
            start_time = time.time()
            train_loss = trainer.train_epoch()
            val_loss = trainer.validate()
            end_time = time.time()

            epoch_time = end_time - start_time

            with open(HISTORY_CSV_PATH, "a", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([epoch, train_loss, val_loss, epoch_time])

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "vocab_size": vocab_size,
            }

            torch.save(checkpoint, CHECKPOINT_DIR / f"checkpoint_epoch_{epoch}.pt")

            # best
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(checkpoint, CHECKPOINT_DIR / "best_checkpoint.pt")
                print(f"New best validation loss: {best_val_loss:.4f}")

            # plot the loss curve
            epoch=[]
            train_losses=[]
            val_losses=[]

            with open(HISTORY_CSV_PATH, "r") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    epoch.append(int(row["epoch"]))
                    train_losses.append(float(row["train_loss"]))
                    val_losses.append(float(row["val_loss"]))

            plt.figure(figsize=(10, 5))
            plt.plot(epoch, train_losses, label="Train Loss")
            plt.plot(epoch, val_losses, label="Validation Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")

            plt.title("Training and Validation Loss")
            plt.legend()
            plt.grid()
            plt.savefig(CHECKPOINT_DIR / "loss_curve.png")
            plt.show()

if __name__ == "__main__":
    main()