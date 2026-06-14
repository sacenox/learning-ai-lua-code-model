"""Train a tiny fixed-context MLP language model with PyTorch.

This is the next step after the bigram model.

The bigram model saw only one character:

    current character -> next character

This MLP model sees a fixed window of previous characters:

    previous 32 characters -> next character

That makes it smarter than the bigram model, but it is still much simpler than
GPT. GPT also uses token embeddings, but replaces this simple MLP with a
Transformer that can decide which previous tokens to pay attention to.

Run from the project root after preparing the corpus:

    PYTHONPATH=src uv run python -m lua_code_model.train_mlp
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
CHECKPOINT_PATH = CHECKPOINT_DIR / "mlp_tiny.pt"

# Model/training settings. These are intentionally small and easy to change.
CONTEXT_SIZE = 32
EMBEDDING_SIZE = 32
HIDDEN_SIZE = 128
BATCH_SIZE = 32
MAX_STEPS = 2_000
EVAL_INTERVAL = 200
EVAL_ITERS = 20
LEARNING_RATE = 3e-3
RANDOM_SEED = 1337

# This prompt appears in the tiny corpus, so the model has a fair chance to
# continue it. Since this is a tiny overfitting experiment, that is okay.
SAMPLE_START_TEXT = "local function count_items(items)"
SAMPLE_NEW_TOKENS = 400
SAMPLE_TEMPERATURE = 0.8
LEFT_PAD_CHAR = "\n"


class FixedContextMLP(nn.Module):
    """A tiny neural language model with a fixed-size context window.

    For each example, the model receives CONTEXT_SIZE token IDs. It then:

    1. looks up an embedding vector for each token
    2. flattens those vectors into one long vector
    3. passes that vector through a hidden layer and ReLU activation
    4. returns logits for the next token

    The key limitation: the context size is fixed. If CONTEXT_SIZE is 32, the
    model can only use the previous 32 characters to predict the next one.
    """

    def __init__(
        self,
        vocab_size: int,
        context_size: int,
        embedding_size: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.context_size = context_size
        self.embedding_size = embedding_size

        self.token_embedding_table = nn.Embedding(vocab_size, embedding_size)
        self.network = nn.Sequential(
            nn.Linear(context_size * embedding_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, vocab_size),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return logits, and optionally the loss if targets are provided.

        input_ids shape:

            batch_size x context_size

        logits shape:

            batch_size x vocab_size

        targets shape:

            batch_size

        Unlike the bigram script, this model makes one prediction per context
        window, not one prediction per position inside the window.
        """

        embeddings = self.token_embedding_table(input_ids)
        batch_size = embeddings.shape[0]

        # embeddings starts as: batch_size x context_size x embedding_size
        # The MLP expects:      batch_size x flattened_features
        flattened = embeddings.reshape(batch_size, self.context_size * self.embedding_size)
        logits = self.network(flattened)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(
        self,
        start_ids: torch.Tensor,
        max_new_tokens: int,
        pad_token_id: int,
        temperature: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Sample new token IDs from the model.

        Generation is autoregressive:

        1. use the current text as context
        2. predict the next token
        3. append that token
        4. repeat

        If the prompt is shorter than context_size, we left-pad it with newlines
        so the model still receives exactly context_size tokens.
        """

        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")

        generated = start_ids.clone()

        for _ in range(max_new_tokens):
            if generated.shape[1] < self.context_size:
                pad_width = self.context_size - generated.shape[1]
                padding = torch.full(
                    (generated.shape[0], pad_width),
                    fill_value=pad_token_id,
                    dtype=torch.long,
                )
                context = torch.cat((padding, generated), dim=1)
            else:
                context = generated[:, -self.context_size :]

            logits, _ = self(context)
            probabilities = F.softmax(logits / temperature, dim=-1)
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
    context_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return random fixed-context examples.

    If the data is:

        abcdef

    and context_size is 4, one possible training example is:

        input:  abcd
        target: e

    The target is one token, immediately after the context window.
    """

    if len(data) <= context_size:
        raise ValueError(f"Need more than {context_size} tokens, got {len(data)}")

    start_positions = torch.randint(
        high=len(data) - context_size,
        size=(batch_size,),
        generator=generator,
    )

    inputs = torch.stack([data[start : start + context_size] for start in start_positions])
    targets = torch.stack([data[start + context_size] for start in start_positions])

    return inputs, targets


@torch.no_grad()
def estimate_loss(
    model: FixedContextMLP,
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
            inputs, targets = get_batch(data, BATCH_SIZE, CONTEXT_SIZE, generator)
            _, loss = model(inputs, targets)
            assert loss is not None
            split_losses[iteration] = loss.item()

        losses[split_name] = split_losses.mean().item()

    model.train()
    return losses


def save_checkpoint(
    model: FixedContextMLP,
    vocab: dict[str, object],
    final_losses: dict[str, float],
) -> None:
    """Save model weights and enough metadata to reload the model later."""

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_name": "fixed_context_mlp",
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "hyperparameters": {
            "context_size": CONTEXT_SIZE,
            "embedding_size": EMBEDDING_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "batch_size": BATCH_SIZE,
            "max_steps": MAX_STEPS,
            "learning_rate": LEARNING_RATE,
            "random_seed": RANDOM_SEED,
            "sample_temperature": SAMPLE_TEMPERATURE,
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

    if LEFT_PAD_CHAR not in char_to_id:
        raise ValueError(f"LEFT_PAD_CHAR={LEFT_PAD_CHAR!r} is not in the vocabulary")

    vocab_size = len(id_to_char)
    model = FixedContextMLP(
        vocab_size=vocab_size,
        context_size=CONTEXT_SIZE,
        embedding_size=EMBEDDING_SIZE,
        hidden_size=HIDDEN_SIZE,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print("Training fixed-context MLP model")
    print(f"  train tokens:    {len(train_data)}")
    print(f"  val tokens:      {len(val_data)}")
    print(f"  vocab size:      {vocab_size}")
    print(f"  context size:    {CONTEXT_SIZE}")
    print(f"  embedding size:  {EMBEDDING_SIZE}")
    print(f"  hidden size:     {HIDDEN_SIZE}")
    print(f"  parameters:      {sum(parameter.numel() for parameter in model.parameters())}")
    print()

    final_losses: dict[str, float] = {}

    for step in range(MAX_STEPS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, train_data, val_data, generator)
            final_losses = losses
            print(f"step {step:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        inputs, targets = get_batch(train_data, BATCH_SIZE, CONTEXT_SIZE, generator)
        _, loss = model(inputs, targets)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    save_checkpoint(model, vocab, final_losses)
    print()
    print(f"Saved checkpoint: {CHECKPOINT_PATH.relative_to(PROJECT_ROOT)}")

    start_ids = torch.tensor([encode(SAMPLE_START_TEXT, char_to_id)], dtype=torch.long)
    pad_token_id = char_to_id[LEFT_PAD_CHAR]
    generated_ids = model.generate(
        start_ids=start_ids,
        max_new_tokens=SAMPLE_NEW_TOKENS,
        pad_token_id=pad_token_id,
        temperature=SAMPLE_TEMPERATURE,
        generator=generator,
    )
    sample = decode(generated_ids[0], id_to_char)

    print()
    print("Sample generation:")
    print("---")
    print(sample)
    print("---")


if __name__ == "__main__":
    main()
