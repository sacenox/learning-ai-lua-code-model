"""Prepare the first tiny Lua corpus.

This script is intentionally simple and uses only the Python standard library.
It teaches the first data-processing ideas we need before training a model:

1. read raw text
2. build a character-level vocabulary
3. encode text characters as integer token IDs
4. split token IDs into train and validation sets
5. write files that later training code can read

Run from the project root:

    PYTHONPATH=src uv run python -m lua_code_model.prepare_tiny_corpus

Or, without uv:

    PYTHONPATH=src python -m lua_code_model.prepare_tiny_corpus
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CORPUS_PATH = PROJECT_ROOT / "data" / "raw" / "tiny_lua_corpus.txt"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_TEXT_PATH = OUTPUT_DIR / "tiny_train.txt"
VAL_TEXT_PATH = OUTPUT_DIR / "tiny_val.txt"
TRAIN_IDS_PATH = OUTPUT_DIR / "tiny_train_ids.txt"
VAL_IDS_PATH = OUTPUT_DIR / "tiny_val_ids.txt"
VOCAB_PATH = OUTPUT_DIR / "tiny_vocab.json"
METADATA_PATH = OUTPUT_DIR / "tiny_metadata.json"

TRAIN_FRACTION = 0.90


def build_vocab(text: str) -> tuple[dict[str, int], list[str]]:
    """Create character <-> integer mappings from the corpus text.

    A tokenizer converts text into tokens. For this first version, a token is
    just one character. Each unique character receives a stable integer ID.
    """

    id_to_char = sorted(set(text))
    char_to_id = {char: token_id for token_id, char in enumerate(id_to_char)}
    return char_to_id, id_to_char


def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    """Convert text into integer token IDs."""

    return [char_to_id[char] for char in text]


def decode(token_ids: Iterable[int], id_to_char: list[str]) -> str:
    """Convert integer token IDs back into text."""

    return "".join(id_to_char[token_id] for token_id in token_ids)


def split_train_val(token_ids: list[int], train_fraction: float) -> tuple[list[int], list[int]]:
    """Split token IDs into training and validation portions.

    The training split is what the model learns from. The validation split is
    held back so we can measure whether the model is only memorizing.
    """

    if len(token_ids) < 2:
        raise ValueError("Need at least two tokens to create train and validation splits.")

    split_at = int(len(token_ids) * train_fraction)

    # Keep both splits non-empty, even for tiny corpora.
    split_at = max(1, min(len(token_ids) - 1, split_at))

    return token_ids[:split_at], token_ids[split_at:]


def write_token_ids(path: Path, token_ids: Iterable[int]) -> None:
    """Write one token ID per line so the file is easy to inspect."""

    path.write_text("\n".join(str(token_id) for token_id in token_ids) + "\n", encoding="utf-8")


def relative(path: Path) -> str:
    """Format paths relative to the project root for readable metadata."""

    return str(path.relative_to(PROJECT_ROOT))


def main() -> None:
    if not RAW_CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing raw corpus: {RAW_CORPUS_PATH}")

    text = RAW_CORPUS_PATH.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Raw corpus is empty: {RAW_CORPUS_PATH}")

    char_to_id, id_to_char = build_vocab(text)
    token_ids = encode(text, char_to_id)

    # Round-trip check: encoding and then decoding should recover the exact text.
    if decode(token_ids, id_to_char) != text:
        raise RuntimeError("Tokenizer round-trip failed: decoded text differs from input text.")

    train_ids, val_ids = split_train_val(token_ids, TRAIN_FRACTION)
    train_text = decode(train_ids, id_to_char)
    val_text = decode(val_ids, id_to_char)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    TRAIN_TEXT_PATH.write_text(train_text, encoding="utf-8")
    VAL_TEXT_PATH.write_text(val_text, encoding="utf-8")
    write_token_ids(TRAIN_IDS_PATH, train_ids)
    write_token_ids(VAL_IDS_PATH, val_ids)

    vocab = {
        "tokenizer": "character",
        "vocab_size": len(id_to_char),
        "id_to_char": id_to_char,
        "char_to_id": char_to_id,
    }
    VOCAB_PATH.write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metadata = {
        "raw_corpus_path": relative(RAW_CORPUS_PATH),
        "train_text_path": relative(TRAIN_TEXT_PATH),
        "validation_text_path": relative(VAL_TEXT_PATH),
        "train_ids_path": relative(TRAIN_IDS_PATH),
        "validation_ids_path": relative(VAL_IDS_PATH),
        "vocab_path": relative(VOCAB_PATH),
        "tokenizer": "character",
        "num_characters": len(text),
        "vocab_size": len(id_to_char),
        "train_tokens": len(train_ids),
        "validation_tokens": len(val_ids),
        "train_fraction_requested": TRAIN_FRACTION,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("Prepared tiny Lua corpus")
    print(f"  raw characters:    {len(text)}")
    print(f"  vocab size:        {len(id_to_char)}")
    print(f"  train tokens:      {len(train_ids)}")
    print(f"  validation tokens: {len(val_ids)}")
    print(f"  output directory:  {relative(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
