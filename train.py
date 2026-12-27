"""Train the tokenizer and model on SciQ. Saves the best checkpoint by validation loss."""
import random

import torch
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.pre_tokenizers import ByteLevel

from model import BLOCK_SIZE, GPTLanguageModel

BATCH_SIZE = 16
MAX_ITERS = 5000
EVAL_INTERVAL = 250
EVAL_ITERS = 50
LEARNING_RATE = 3e-4
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "<QUESTION>", "<CONTEXT>", "<ANSWER>"]


def build_tokenizer(train_split):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = trainers.BpeTrainer(
        vocab_size=3000,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )
    texts = (ex[key] for ex in train_split for key in ("question", "support", "correct_answer"))
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def encode_example(example, tokenizer):
    question_ids = tokenizer.encode(
        f"<QUESTION>\n{example['question'].strip()}\n<CONTEXT>\n"
    ).ids
    support_ids = tokenizer.encode(example["support"].strip() + "\n<ANSWER>\n").ids
    answer_ids = tokenizer.encode(example["correct_answer"].strip()).ids
    answer_ids = answer_ids[:47] + [tokenizer.token_to_id("[EOS]")]

    max_prompt_len = BLOCK_SIZE - len(answer_ids) - 1
    support_ids = support_ids[: max(0, max_prompt_len - len(question_ids))]
    prompt_ids = question_ids[:max_prompt_len] + support_ids

    return {
        "input_ids": [tokenizer.token_to_id("[BOS]")] + prompt_ids + answer_ids,
        "labels": [-100] * (1 + len(prompt_ids)) + answer_ids,
    }


def get_batch(examples, pad_id, device):
    selected = random.sample(examples, BATCH_SIZE)
    max_len = max(len(ex["input_ids"]) for ex in selected)
    x = [ex["input_ids"] + [pad_id] * (max_len - len(ex["input_ids"])) for ex in selected]
    y = [ex["labels"] + [-100] * (max_len - len(ex["labels"])) for ex in selected]
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


@torch.no_grad()
def estimate_loss(model, splits, pad_id, device):
    model.eval()
    results = {}
    for name, examples in splits.items():
        losses = [model(*get_batch(examples, pad_id, device))[1].item() for _ in range(EVAL_ITERS)]
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main():
    torch.manual_seed(1337)
    random.seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = load_dataset("allenai/sciq")
    tokenizer = build_tokenizer(ds["train"])
    tokenizer.save("science_tokenizer.json")
    pad_id = tokenizer.token_to_id("[PAD]")

    data = {
        split: [encode_example(ex, tokenizer) for ex in ds[split]]
        for split in ("train", "validation", "test")
    }

    model = GPTLanguageModel(tokenizer.get_vocab_size(), pad_id).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    best_val = float("inf")
    for step in range(MAX_ITERS):
        if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:
            losses = estimate_loss(
                model, {"train": data["train"], "val": data["validation"]}, pad_id, device
            )
            print(f"Step {step}: train {losses['train']:.4f}, val {losses['val']:.4f}")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(model.state_dict(), "model.pt")

        _, loss = model(*get_batch(data["train"], pad_id, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.load_state_dict(torch.load("model.pt", map_location=device))
    test = estimate_loss(model, {"test": data["test"]}, pad_id, device)["test"]
    print(f"Best val loss {best_val:.4f}, test loss {test:.4f}")


if __name__ == "__main__":
    main()
