# Inference and sampling from a checkpoint

This note explains the separate sampling script:

```text
src/lua_code_model/sample.py
```

## Training vs inference

Training means:

```text
load data -> predict next tokens -> compute loss -> update weights -> save checkpoint
```

Inference/sampling means:

```text
load checkpoint -> encode prompt -> predict next token -> sample -> repeat
```

During inference, the model weights are not updated. We call `model.eval()` and use `@torch.no_grad()` so PyTorch does not track gradients.

## Basic command

From the project root:

```bash
PYTHONPATH=src uv run python -m lua_code_model.sample
```

By default, this loads:

```text
checkpoints/gpt_tiny.pt
```

and continues the prompt:

```text
local function
```

## Useful options

```bash
PYTHONPATH=src uv run python -m lua_code_model.sample \
  --checkpoint checkpoints/gpt_tiny.pt \
  --prompt "local function" \
  --max-new-tokens 300 \
  --temperature 0.8 \
  --seed 1337
```

The same script can load all current checkpoint types:

```text
checkpoints/bigram_tiny.pt
checkpoints/mlp_tiny.pt
checkpoints/gpt_tiny.pt
```

## Temperature reminder

Temperature changes how random sampling is:

- lower temperature: safer, more repetitive, more likely to choose high-probability characters
- higher temperature: more surprising, more chaotic, more likely to choose low-probability characters

The model produces logits. During sampling, the script uses:

```text
softmax(logits / temperature)
```

then samples one next character from that probability distribution.

## Vocabulary limitation

The prompt must use only characters that existed in the training corpus. This is because the current tokenizer is character-level and has no unknown-token fallback yet.
