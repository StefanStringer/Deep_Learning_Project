import torch

from pathlib import Path
from tokenizers import Tokenizer

from training.dataset import MultiTaskDataset
from training.model import miniVLA
from training.trainer import Trainer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = PROJECT_ROOT / "training" / "tokenizer.json"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "miniVLA_M5"

EPOCHS = 500
BATCH_SIZE = 64
LEARNING_RATE = 1e-4

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    train_dataset = MultiTaskDataset(split="train")
    val_dataset = MultiTaskDataset(split="val")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    vocab_size = tokenizer.get_vocab_size()

    model = miniVLA(vocab_size=vocab_size, d_model=128)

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

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss = trainer.train_epoch()
        val_loss = trainer.validate()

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

if __name__ == "__main__":
    main()