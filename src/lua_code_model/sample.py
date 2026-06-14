"""Generate text from a saved tiny language-model checkpoint.

Training updates model weights. Inference/sampling only *uses* already-saved
weights to predict and sample more text.

Run from the project root after training at least one model:

    PYTHONPATH=src uv run python -m lua_code_model.sample

Examples:

    PYTHONPATH=src uv run python -m lua_code_model.sample \
        --checkpoint checkpoints/gpt_tiny.pt \
        --prompt "local function" \
        --max-new-tokens 300 \
        --temperature 0.8

    PYTHONPATH=src uv run python -m lua_code_model.sample \
        --checkpoint checkpoints/mlp_tiny.pt \
        --prompt "for i ="
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lua_code_model.train_bigram import BigramLanguageModel
from lua_code_model.train_gpt import TinyGPTLanguageModel
from lua_code_model.train_mlp import FixedContextMLP


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_CHECKPOINT_PATH = CHECKPOINT_DIR / "gpt_tiny.pt"

DEFAULT_PROMPT = "local function"
DEFAULT_MAX_NEW_TOKENS = 400
DEFAULT_TEMPERATURE = 0.8
DEFAULT_SEED = 1337
LEFT_PAD_CHAR = "\n"


def parse_args() -> argparse.Namespace:
    """Read command-line options for sampling."""

    parser = argparse.ArgumentParser(
        description="Generate text from a saved tiny Lua language-model checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to a checkpoint produced by train_bigram, train_mlp, or train_gpt.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Text the model should continue. Every character must exist in the saved vocabulary.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Number of new character tokens to sample after the prompt.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling randomness. Lower is safer/repetitive; higher is more surprising.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for repeatable sampling.",
    )
    parser.add_argument(
        "--show-metadata",
        action="store_true",
        help="Print checkpoint losses and hyperparameters before the generated text.",
    )
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint saved by one of the training scripts."""

    if not path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {path}. Train a model first, for example: "
            "PYTHONPATH=src uv run python -m lua_code_model.train_gpt"
        )

    # The checkpoint is a local file produced by our own training scripts. It
    # stores both tensors and small Python metadata dictionaries.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint to be a dict, got {type(checkpoint).__name__}")

    return checkpoint


def read_vocab(checkpoint: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    """Return id->character and character->id vocabulary mappings."""

    vocab = checkpoint.get("vocab")
    if not isinstance(vocab, dict):
        raise TypeError("Checkpoint does not contain the expected vocabulary dictionary")

    id_to_char = vocab.get("id_to_char")
    char_to_id = vocab.get("char_to_id")
    if not isinstance(id_to_char, list) or not isinstance(char_to_id, dict):
        raise TypeError("Checkpoint vocabulary has an unexpected format")

    return id_to_char, char_to_id


def encode(text: str, char_to_id: dict[str, int]) -> torch.Tensor:
    """Convert prompt text into a 1 x prompt_length tensor of character IDs."""

    if not text:
        raise ValueError("prompt must contain at least one character")

    unknown_chars = sorted(set(text) - set(char_to_id))
    if unknown_chars:
        raise ValueError(
            "Prompt contains characters that are not in this tiny vocabulary: "
            f"{unknown_chars}. Try a prompt using characters from the training corpus."
        )

    token_ids = [char_to_id[char] for char in text]
    return torch.tensor([token_ids], dtype=torch.long)


def decode(token_ids: torch.Tensor, id_to_char: list[str]) -> str:
    """Convert a 1D tensor of character IDs back to text."""

    return "".join(id_to_char[int(token_id)] for token_id in token_ids.tolist())


def require_hparam(hyperparameters: dict[str, Any], name: str) -> Any:
    """Read a required hyperparameter with a clearer error message."""

    if name not in hyperparameters:
        raise KeyError(f"Checkpoint is missing required hyperparameter: {name}")
    return hyperparameters[name]


def build_model(checkpoint: dict[str, Any], vocab_size: int) -> nn.Module:
    """Recreate the right model architecture, then load saved weights into it."""

    model_name = checkpoint.get("model_name")
    hyperparameters = checkpoint.get("hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        raise TypeError("Checkpoint hyperparameters have an unexpected format")

    if model_name == "bigram":
        model: nn.Module = BigramLanguageModel(vocab_size=vocab_size)
    elif model_name == "fixed_context_mlp":
        model = FixedContextMLP(
            vocab_size=vocab_size,
            context_size=int(require_hparam(hyperparameters, "context_size")),
            embedding_size=int(require_hparam(hyperparameters, "embedding_size")),
            hidden_size=int(require_hparam(hyperparameters, "hidden_size")),
        )
    elif model_name == "tiny_gpt":
        model = TinyGPTLanguageModel(
            vocab_size=vocab_size,
            block_size=int(require_hparam(hyperparameters, "block_size")),
            n_embd=int(require_hparam(hyperparameters, "n_embd")),
            n_head=int(require_hparam(hyperparameters, "n_head")),
            n_layer=int(require_hparam(hyperparameters, "n_layer")),
            dropout=float(require_hparam(hyperparameters, "dropout")),
        )
    else:
        raise ValueError(f"Unsupported checkpoint model_name: {model_name!r}")

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint does not contain the expected model_state_dict")

    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def generate_bigram(
    model: BigramLanguageModel,
    start_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Generate from a bigram checkpoint, with temperature support."""

    generated = start_ids.clone()

    for _ in range(max_new_tokens):
        last_token = generated[:, -1:]
        logits, _ = model(last_token)
        next_token_logits = logits[:, -1, :] / temperature
        probabilities = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1, generator=generator)
        generated = torch.cat((generated, next_token), dim=1)

    return generated


@torch.no_grad()
def generate_text(
    model: nn.Module,
    model_name: str,
    start_ids: torch.Tensor,
    char_to_id: dict[str, int],
    max_new_tokens: int,
    temperature: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Dispatch to the generation method required by the saved model type."""

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be zero or greater")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")

    if model_name == "bigram":
        if not isinstance(model, BigramLanguageModel):
            raise TypeError("Expected BigramLanguageModel for bigram checkpoint")
        return generate_bigram(model, start_ids, max_new_tokens, temperature, generator)

    if model_name == "fixed_context_mlp":
        if not isinstance(model, FixedContextMLP):
            raise TypeError("Expected FixedContextMLP for fixed_context_mlp checkpoint")
        if LEFT_PAD_CHAR not in char_to_id:
            raise ValueError(f"Padding character {LEFT_PAD_CHAR!r} is not in the saved vocabulary")
        return model.generate(
            start_ids=start_ids,
            max_new_tokens=max_new_tokens,
            pad_token_id=char_to_id[LEFT_PAD_CHAR],
            temperature=temperature,
            generator=generator,
        )

    if model_name == "tiny_gpt":
        if not isinstance(model, TinyGPTLanguageModel):
            raise TypeError("Expected TinyGPTLanguageModel for tiny_gpt checkpoint")
        return model.generate(
            start_ids=start_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            generator=generator,
        )

    raise ValueError(f"Unsupported checkpoint model_name: {model_name!r}")


def print_metadata(checkpoint: dict[str, Any]) -> None:
    """Print useful checkpoint details for learning/debugging."""

    print("Checkpoint metadata")
    print(f"  model:        {checkpoint.get('model_name')}")
    print(f"  final losses: {checkpoint.get('final_losses')}")
    print(f"  hparams:      {checkpoint.get('hyperparameters')}")
    print()


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    checkpoint = load_checkpoint(args.checkpoint)
    id_to_char, char_to_id = read_vocab(checkpoint)
    model_name = checkpoint.get("model_name")
    if not isinstance(model_name, str):
        raise TypeError("Checkpoint model_name is missing or invalid")

    model = build_model(checkpoint, vocab_size=len(id_to_char))
    start_ids = encode(args.prompt, char_to_id)
    generated_ids = generate_text(
        model=model,
        model_name=model_name,
        start_ids=start_ids,
        char_to_id=char_to_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        generator=generator,
    )
    generated_text = decode(generated_ids[0], id_to_char)

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Prompt: {args.prompt!r}")
    print(f"Temperature: {args.temperature}")
    print(f"New tokens: {args.max_new_tokens}")
    print()

    if args.show_metadata:
        print_metadata(checkpoint)

    print("Generated text:")
    print("---")
    print(generated_text)
    print("---")


if __name__ == "__main__":
    main()
