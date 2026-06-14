# Lua Code Model

A tiny, educational language-model project focused on Lua code and Lua documentation.

The goal is to learn the pieces of a GPT-style model one at a time, starting with the smallest possible end-to-end dataset pipeline.

## Current milestone

This repo currently contains:

- a small hand-written Lua corpus in `data/raw/tiny_lua_corpus.txt`
- a source log in `data/SOURCES.md`
- a standard-library-only preparation script in `src/lua_code_model/prepare_tiny_corpus.py`
- short learning notes in `notes/001-first-dataset.md`

## Prepare the tiny corpus

From the project root:

```bash
PYTHONPATH=src uv run python -m lua_code_model.prepare_tiny_corpus
```

This project currently has no third-party Python dependencies. If you are not using `uv`, the same script can be run with plain Python:

```bash
PYTHONPATH=src python -m lua_code_model.prepare_tiny_corpus
```

The script writes generated files to `data/processed/`:

- `tiny_train.txt` and `tiny_val.txt`: human-readable text splits
- `tiny_train_ids.txt` and `tiny_val_ids.txt`: one character token ID per line
- `tiny_vocab.json`: character-to-ID mapping
- `tiny_metadata.json`: basic dataset statistics

## Next likely step

After this pipeline is clear, the next milestone is to add PyTorch and train a very small model to predict the next character.

We should ask before adding PyTorch because it is the first third-party dependency.
