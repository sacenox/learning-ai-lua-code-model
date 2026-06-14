"""Train a tiny bigram language model with PyTorch.

A language model learns to predict the next token.

For this first model, the token is still just one character. The model is a
"bigram" model because it only looks at one token of context:

    current character -> predicted next character

This is much simpler than GPT. GPT uses many previous tokens as context and a
Transformer architecture. This file starts smaller so the PyTorch training loop
is easy to study.

Run from the project root after preparing the corpus:

    PYTHONPATH=src uv run python -m lua_code_model.train_bigram
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

TRAIN_IDS_PATH = PROCESSED_DIR / "tiny_train_ids.txt"
VAL_IDS_PATH = PROCESSED_DIR / "tiny_val_ids.txt"
VOCAB_PATH = PROCESSED_DIR / "tiny_vocab.json"
CHECKPOINT_PATH = CHECKPOINT_DIR / "bigram_tiny.pt"

# These values are deliberately small so training is quick and inspectable.
BATCH_SIZE = 32
BLOCK_SIZE = 32
MAX_STEPS = 1_000
EVAL_INTERVAL = 100
EVAL_ITERS = 20
LEARNING_RATE = 0.1
RANDOM_SEED = 1337
SAMPLE_START_TEXT = "local"
SAMPLE_NEW_TOKENS = 300


class BigramLanguageModel(nn.Module):
    """A tiny neural language model that predicts one character from one character.

    The model owns one trainable table with shape:

        vocab_size x vocab_size

    For each input token ID, PyTorch selects one row from the table. That row is
    a score for every possible next token.

    Those raw scores are called logits. Cross-entropy loss turns the logits into
    a training signal that says, "make the correct next token more likely."
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return logits, and optionally the loss if targets are provided.

        input_ids has shape:

            batch_size x block_size

        logits has shape:

            batch_size x block_size x vocab_size

        Each position in the input predicts the next token at the same position
        in targets.
        """

        logits = self.token_embedding_table(input_ids)

        if targets is None:
            return logits, None

        # PyTorch cross_entropy expects classes in the second dimension:
        #   logits:  (examples, classes)
        #   targets: (examples,)
        #
        # Our logits are 3D because we have a batch of short sequences. Flatten
        # batch and time together so every character prediction becomes one
        # training example.
        batch_size, block_size, vocab_size = logits.shape
        logits_flat = logits.view(batch_size * block_size, vocab_size)
        targets_flat = targets.view(batch_size * block_size)
        loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(
        self,
        start_ids: torch.Tensor,
        max_new_tokens: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Sample new token IDs from the model.

        Because this is a bigram model, only the most recent token matters when
        choosing the next token.
        """

        generated = start_ids

        for _ in range(max_new_tokens):
            last_token = generated[:, -1:]
            logits, _ = self(last_token)
            next_token_logits = logits[:, -1, :]
            probabilities = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1, generator=generator)
            generated = torch.cat((generated, next_token), dim=1)

        return generated


def load_token_ids(path: Path) -> torch.Tensor:
    """Load one integer token ID per line into a PyTorch tensor."""

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: PYTHONPATH=src uv run python -m lua_code_model.prepare_tiny_corpus"
        )

    ids = [int(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return torch.tensor(ids, dtype=torch.long)


def load_vocab() -> dict[str, object]:
    """Load the character vocabulary created by the preparation script."""

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            f"Missing {VOCAB_PATH}. Run: PYTHONPATH=src uv run python -m lua_code_model.prepare_tiny_corpus"
        )

    return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))


def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    """Convert text to character token IDs using the saved vocabulary."""

    unknown_chars = sorted(set(text) - set(char_to_id))
    if unknown_chars:
        raise ValueError(f"Text contains characters that are not in the tiny vocabulary: {unknown_chars}")

    return [char_to_id[char] for char in text]


def decode(token_ids: torch.Tensor, id_to_char: list[str]) -> str:
    """Convert token IDs back to text."""

    return "".join(id_to_char[token_id] for token_id in token_ids.tolist())


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a random batch of input/target examples.

    If the data is:

        abcdef

    and block_size is 4, one possible training example is:

        input:  abcd
        target: bcde

    The target is shifted one character to the right because the task is next
    character prediction.
    """

    if len(data) <= block_size:
        raise ValueError(f"Need more than {block_size} tokens, got {len(data)}")

    start_positions = torch.randint(
        high=len(data) - block_size,
        size=(batch_size,),
        generator=generator,
    )

    inputs = torch.stack([data[start : start + block_size] for start in start_positions])
    targets = torch.stack([data[start + 1 : start + block_size + 1] for start in start_positions])

    return inputs, targets


@torch.no_grad()
def estimate_loss(
    model: BigramLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    generator: torch.Generator,
) -> dict[str, float]:
    """Estimate train and validation loss without updating model weights."""

    model.eval()
    losses: dict[str, float] = {}

    for split_name, data in [("train", train_data), ("val", val_data)]:
        split_losses = torch.zeros(EVAL_ITERS)

        for iteration in range(EVAL_ITERS):
            inputs, targets = get_batch(data, BATCH_SIZE, BLOCK_SIZE, generator)
            _, loss = model(inputs, targets)
            assert loss is not None
            split_losses[iteration] = loss.item()

        losses[split_name] = split_losses.mean().item()

    model.train()
    return losses


def save_checkpoint(
    model: BigramLanguageModel,
    vocab: dict[str, object],
    final_losses: dict[str, float],
) -> None:
    """Save model weights and enough metadata to reload the model later."""

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_name": "bigram",
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "hyperparameters": {
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "max_steps": MAX_STEPS,
            "learning_rate": LEARNING_RATE,
            "random_seed": RANDOM_SEED,
        },
        "final_losses": final_losses,
    }

    torch.save(checkpoint, CHECKPOINT_PATH)


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_data = load_token_ids(TRAIN_IDS_PATH)
    val_data = load_token_ids(VAL_IDS_PATH)
    vocab = load_vocab()

    id_to_char = vocab["id_to_char"]
    char_to_id = vocab["char_to_id"]
    if not isinstance(id_to_char, list) or not isinstance(char_to_id, dict):
        raise TypeError("Unexpected vocabulary format. Re-run prepare_tiny_corpus.py.")

    vocab_size = len(id_to_char)
    model = BigramLanguageModel(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print("Training tiny bigram model")
    print(f"  train tokens: {len(train_data)}")
    print(f"  val tokens:   {len(val_data)}")
    print(f"  vocab size:   {vocab_size}")
    print(f"  parameters:   {sum(parameter.numel() for parameter in model.parameters())}")
    print()

    final_losses: dict[str, float] = {}

    for step in range(MAX_STEPS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, train_data, val_data, generator)
            final_losses = losses
            print(f"step {step:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        inputs, targets = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE, generator)
        _, loss = model(inputs, targets)
        assert loss is not None

        # Standard PyTorch training pattern:
        # 1. clear old gradients
        # 2. compute new gradients with backpropagation
        # 3. update parameters with the optimizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    save_checkpoint(model, vocab, final_losses)
    print()
    print(f"Saved checkpoint: {CHECKPOINT_PATH.relative_to(PROJECT_ROOT)}")

    start_ids = torch.tensor([encode(SAMPLE_START_TEXT, char_to_id)], dtype=torch.long)
    generated_ids = model.generate(start_ids, SAMPLE_NEW_TOKENS, generator)
    sample = decode(generated_ids[0], id_to_char)

    print()
    print("Sample generation:")
    print("---")
    print(sample)
    print("---")


if __name__ == "__main__":
    main()
