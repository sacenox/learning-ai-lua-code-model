"""Train a tiny GPT-style Transformer language model with PyTorch.

This is the next step after the fixed-context MLP.

The MLP saw a fixed window and flattened it:

    previous 32 characters -> one long vector -> next character

This GPT-style model keeps the sequence structure. Each position can use
causal self-attention to decide which earlier positions are useful:

    previous characters -> attention over earlier characters -> next character

It is still tiny and educational, not a useful coding assistant.

Run from the project root after preparing the corpus:

    PYTHONPATH=src uv run python -m lua_code_model.train_gpt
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
CHECKPOINT_PATH = CHECKPOINT_DIR / "gpt_tiny.pt"

# Tiny GPT hyperparameters. These are deliberately small enough to study.
BATCH_SIZE = 16
BLOCK_SIZE = 64
MAX_STEPS = 2_000
EVAL_INTERVAL = 200
EVAL_ITERS = 20
LEARNING_RATE = 1e-3
RANDOM_SEED = 1337

N_EMBD = 64
N_HEAD = 4
N_LAYER = 2
DROPOUT = 0.0

SAMPLE_START_TEXT = "local function"
SAMPLE_NEW_TOKENS = 500
SAMPLE_TEMPERATURE = 0.8


class CausalSelfAttentionHead(nn.Module):
    """One self-attention head.

    Self-attention lets each token position gather information from other token
    positions in the same sequence.

    This is a *causal* head because it is masked so a position can only look at
    itself and earlier positions. That keeps the model honest for next-token
    prediction: it cannot peek at future answers.
    """

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Lower-triangular mask. For a sequence of length T, tril[:T, :T]
        # allows attention to current and previous positions, but blocks future
        # positions.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, channels = x.shape

        keys = self.key(x)      # batch_size x sequence_length x head_size
        queries = self.query(x) # batch_size x sequence_length x head_size

        # Attention scores answer: how relevant is each key to each query?
        # The scaling keeps values numerically stable as head_size grows.
        attention_scores = queries @ keys.transpose(-2, -1) * (keys.shape[-1] ** -0.5)

        # Hide future positions by setting their scores to -infinity. After
        # softmax, those positions receive probability 0.
        attention_scores = attention_scores.masked_fill(
            self.tril[:sequence_length, :sequence_length] == 0,
            float("-inf"),
        )

        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        values = self.value(x)
        output = attention_weights @ values
        return output


class MultiHeadCausalSelfAttention(nn.Module):
    """Run several attention heads in parallel and combine their outputs.

    Each head can learn a different kind of relationship. For example, one head
    might focus on nearby syntax while another focuses on earlier names or
    indentation-like patterns.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd={n_embd} must be divisible by n_head={n_head}")

        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [CausalSelfAttentionHead(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.projection = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head_outputs = [head(x) for head in self.heads]
        concatenated = torch.cat(head_outputs, dim=-1)
        projected = self.projection(concatenated)
        return self.dropout(projected)


class FeedForward(nn.Module):
    """A small MLP applied independently to each token position.

    Attention mixes information across positions. The feed-forward network then
    gives each position more nonlinear processing capacity.
    """

    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TransformerBlock(nn.Module):
    """One GPT-style Transformer block.

    A block has two main sub-layers:

    1. causal self-attention: tokens exchange information with earlier tokens
    2. feed-forward MLP: each token's representation is processed further

    Residual connections add each sub-layer's output back to its input. LayerNorm
    keeps activations in a healthier range for training.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = MultiHeadCausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.feed_forward = FeedForward(n_embd, dropout)
        self.layer_norm_1 = nn.LayerNorm(n_embd)
        self.layer_norm_2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm Transformer style:
        # normalize -> sub-layer -> residual add
        x = x + self.self_attention(self.layer_norm_1(x))
        x = x + self.feed_forward(self.layer_norm_2(x))
        return x


class TinyGPTLanguageModel(nn.Module):
    """A tiny character-level GPT-style language model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.block_size = block_size

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[TransformerBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.final_layer_norm = nn.LayerNorm(n_embd)
        self.language_model_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return logits, and optionally loss if targets are provided.

        input_ids shape:

            batch_size x block_size

        logits shape:

            batch_size x block_size x vocab_size

        Unlike the fixed-context MLP, GPT predicts the next token at every
        position in the block, not only after the block.
        """

        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.block_size:
            raise ValueError(f"Cannot process sequence length {sequence_length}; block_size is {self.block_size}")

        token_embeddings = self.token_embedding_table(input_ids)
        positions = torch.arange(sequence_length)
        position_embeddings = self.position_embedding_table(positions)

        # Add token identity and position information.
        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.final_layer_norm(x)
        logits = self.language_model_head(x)

        if targets is None:
            return logits, None

        batch_size, sequence_length, vocab_size = logits.shape
        logits_flat = logits.reshape(batch_size * sequence_length, vocab_size)
        targets_flat = targets.reshape(batch_size * sequence_length)
        loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(
        self,
        start_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Autoregressively sample new token IDs from the model."""

        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")

        generated = start_ids.clone()

        for _ in range(max_new_tokens):
            # The model can only see block_size tokens at a time.
            context = generated[:, -self.block_size :]
            logits, _ = self(context)

            # Only the final position's logits predict the next new token.
            next_token_logits = logits[:, -1, :] / temperature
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
    """Return a random batch of input/target blocks.

    If the data is:

        abcdef

    and block_size is 4, one possible training example is:

        input:  abcd
        target: bcde

    GPT predicts the next token at every position in the input block.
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
    model: TinyGPTLanguageModel,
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
    model: TinyGPTLanguageModel,
    vocab: dict[str, object],
    final_losses: dict[str, float],
) -> None:
    """Save model weights and enough metadata to reload the model later."""

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_name": "tiny_gpt",
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "hyperparameters": {
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "max_steps": MAX_STEPS,
            "learning_rate": LEARNING_RATE,
            "random_seed": RANDOM_SEED,
            "n_embd": N_EMBD,
            "n_head": N_HEAD,
            "n_layer": N_LAYER,
            "dropout": DROPOUT,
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

    vocab_size = len(id_to_char)
    model = TinyGPTLanguageModel(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print("Training tiny GPT-style Transformer model")
    print(f"  train tokens: {len(train_data)}")
    print(f"  val tokens:   {len(val_data)}")
    print(f"  vocab size:   {vocab_size}")
    print(f"  block size:   {BLOCK_SIZE}")
    print(f"  embedding:    {N_EMBD}")
    print(f"  heads:        {N_HEAD}")
    print(f"  layers:       {N_LAYER}")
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

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    save_checkpoint(model, vocab, final_losses)
    print()
    print(f"Saved checkpoint: {CHECKPOINT_PATH.relative_to(PROJECT_ROOT)}")

    start_ids = torch.tensor([encode(SAMPLE_START_TEXT, char_to_id)], dtype=torch.long)
    generated_ids = model.generate(
        start_ids=start_ids,
        max_new_tokens=SAMPLE_NEW_TOKENS,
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
