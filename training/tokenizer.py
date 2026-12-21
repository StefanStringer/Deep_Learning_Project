from pathlib import Path
import json

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

PROJECT_ROOT = Path(__file__).parent.parent

MANIFEST_PATH = PROJECT_ROOT / "data" / "multitask_raw_v1" / "manifest.jsonl"

VOCAB_SIZE = 512
MAX_LENGTH = 128

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>"
]

def load_training_texts():
    texts = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            if record.get("split") == "train":
                texts.append(record["instruction"])

    return texts

def train_tokenizer():

    texts = load_training_texts()
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(texts, trainer=trainer)

    # add bos eos
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[
            ("<bos>", tokenizer.token_to_id("<bos>")),
            ("<eos>", tokenizer.token_to_id("<eos>")),
        ],
    )

    # add padding and truncation
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>", length=MAX_LENGTH)
    tokenizer.enable_truncation(max_length=MAX_LENGTH)

    tokenizer.save(str(Path(__file__).parent / "tokenizer.json"))

    return tokenizer

if __name__ == "__main__":

    tokenizer = train_tokenizer()

    test_text = "grasp the red cuboid and leave it at the green ball."

    encoded = tokenizer.encode(test_text)
    print(f"Encoded: {encoded.ids}")
