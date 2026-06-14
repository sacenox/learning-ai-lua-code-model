# Session handoff: tiny Lua language model

This note captures enough context to continue the project in a future session without rereading the full chat.

## Project intent

This is an educational language-model project for Lua code/documentation continuation experiments.

The goal is learning the pieces of a GPT-style language model, not building a useful coding assistant.

Current implementation is character-level, local-first, small, and intentionally readable.

## Environment and dependency state

- Package manager: `uv`
- Python project file: `pyproject.toml`
- Third-party dependency added so far: `torch`
- Do not add new dependencies without explicit user approval.

Useful commands:

```bash
uv sync
PYTHONPATH=src uv run python -m lua_code_model.prepare_tiny_corpus
PYTHONPATH=src uv run python -m lua_code_model.train_bigram
PYTHONPATH=src uv run python -m lua_code_model.train_mlp
PYTHONPATH=src uv run python -m lua_code_model.train_gpt
```

PyTorch may print a warning about NumPy not being installed. The current scripts do not need NumPy, so we intentionally did not add it.

## Data pipeline

Raw input:

```text
data/raw/tiny_lua_corpus.txt
```

Source tracking:

```text
data/SOURCES.md
```

Preparation script:

```text
src/lua_code_model/prepare_tiny_corpus.py
```

Generated outputs:

```text
data/processed/tiny_train.txt
data/processed/tiny_val.txt
data/processed/tiny_train_ids.txt
data/processed/tiny_val_ids.txt
data/processed/tiny_vocab.json
data/processed/tiny_metadata.json
```

The current tokenizer is character-level:

```text
text -> characters -> integer token IDs
```

The current split is 90% train / 10% validation.

Last observed prep stats:

```text
raw characters:    1008
vocab size:        51
train tokens:      907
validation tokens: 101
```

## Models implemented

### 1. Bigram model

File:

```text
src/lua_code_model/train_bigram.py
```

Checkpoint:

```text
checkpoints/bigram_tiny.pt
```

Concept:

```text
current character -> next character
```

Purpose: teach tensors, logits, loss, gradients, optimizer steps, checkpointing, and simple generation.

### 2. Fixed-context MLP

File:

```text
src/lua_code_model/train_mlp.py
```

Checkpoint:

```text
checkpoints/mlp_tiny.pt
```

Concept:

```text
previous 32 characters -> embeddings -> flatten -> hidden layer -> logits -> next character
```

Purpose: teach embeddings, hidden layers, ReLU activation, fixed context windows, temperature during generation, and overfitting.

Last observed behavior: it memorized the tiny training corpus very strongly.

### 3. Tiny GPT-style Transformer

File:

```text
src/lua_code_model/train_gpt.py
```

Checkpoint:

```text
checkpoints/gpt_tiny.pt
```

Concept:

```text
token IDs -> token embeddings + position embeddings -> Transformer blocks -> logits
```

Implemented GPT concepts:

- causal self-attention
- query/key/value projections
- causal mask using a lower-triangular matrix
- multi-head attention
- feed-forward MLP inside each Transformer block
- residual connections
- LayerNorm
- autoregressive generation

Tiny GPT settings at last run:

```python
BATCH_SIZE = 16
BLOCK_SIZE = 64
MAX_STEPS = 2_000
LEARNING_RATE = 1e-3
N_EMBD = 64
N_HEAD = 4
N_LAYER = 2
DROPOUT = 0.0
SAMPLE_TEMPERATURE = 0.8
```

Last observed GPT stats:

```text
train tokens: 907
val tokens:   101
vocab size:   51
parameters:   110387
step 0 train loss:    4.0653
step 2000 train loss: 0.0829
step 2000 val loss:   6.3499
```

Interpretation: the model learned/memorized the tiny training data and overfit, which is expected at this stage.

## Learning concepts already discussed

The user has a working understanding of:

- why we track data sources/licenses
- character tokenization
- train/validation split
- tensors as numeric arrays
- logits as raw prediction scores
- softmax converting logits to probabilities
- cross-entropy loss as model surprise/error signal
- gradients from `loss.backward()`
- optimizers using gradients to update parameters
- checkpoints as saved model weights/metadata
- training steps vs epochs
- activation functions, especially ReLU
- hidden layers as internal learned representation spaces
- temperature as `softmax(logits / temperature)` during sampling
- overfitting as low train loss but poor validation performance
- broad Transformer/GPT concepts
- GPT vs BERT vs BART-style model families

## Important observed behavior

Repeated or malformed generated strings from tiny GPT, such as repeated letters, are considered symptoms rather than obvious bugs.

Likely causes:

- character-level generation is fragile
- corpus is extremely small
- model is overfitting and partially recalling phrases
- probabilistic sampling with temperature can choose imperfect next characters
- no top-k/top-p/repetition-penalty decoding yet

## Current notes files

```text
notes/001-first-dataset.md
notes/002-bigram-pytorch.md
notes/003-fixed-context-mlp.md
notes/004-tiny-gpt.md
notes/005-session-handoff.md
```

## Recommended next step

Add a separate sampling script that loads checkpoints without retraining.

Suggested file:

```text
src/lua_code_model/sample.py
```

Possible goals for that script:

- choose checkpoint path or model type
- load saved vocabulary and model weights
- accept a prompt from the command line
- expose generation settings such as `--temperature` and `--max-new-tokens`
- generate text without running training again

This would reinforce the distinction between:

```text
training: update model weights
inference/sampling: use saved weights to generate text
```

## Later possible milestones

After a sampling script:

1. Refactor duplicated helper code across training scripts.
2. Add top-k sampling to make generation controls more visible.
3. Add a small amount of real, legally usable Lua documentation/source data after recording it in `data/SOURCES.md`.
4. Compare model behavior before/after adding data.
5. Add experiment logs for runs and hyperparameters.
6. Eventually consider a byte-level or subword tokenizer, but not yet.
