# Tiny GPT-style Transformer

This milestone introduces a very small GPT-style model.

The model is still character-level and trained on the tiny Lua corpus, but the architecture is now Transformer-based.

## Previous models

Bigram:

```text
current character -> next character
```

Fixed-context MLP:

```text
previous 32 characters -> flatten everything -> next character
```

Tiny GPT:

```text
previous characters -> self-attention -> next-character predictions at every position
```

## Token embeddings and position embeddings

The model starts with token IDs.

Each token ID gets a learned token embedding:

```text
what character is this?
```

GPT also adds a position embedding:

```text
where is this character in the block?
```

The input representation is:

```text
token embedding + position embedding
```

This matters because order changes meaning. `local function` and `function local` contain similar characters, but in different positions.

## Self-attention

Self-attention lets each position gather information from other positions.

For every token position, the model computes:

- query: what am I looking for?
- key: what information do I contain?
- value: what information should I pass along?

Attention compares queries to keys. Then it uses softmax to create attention weights. Finally, it mixes values using those weights.

Conceptually:

```text
attention scores  = query dot key
attention weights = softmax(scores)
output            = weighted sum of values
```

So self-attention means:

```text
for this position, choose which earlier positions are useful
```

## Causal mask

GPT predicts future tokens from past tokens.

During training, the answer is present later in the sequence, so we must prevent cheating.

The causal mask blocks each position from seeing future positions.

For example, position 4 may see:

```text
1, 2, 3, 4
```

but not:

```text
5, 6, 7, ...
```

That is why the attention head uses a lower-triangular matrix called `tril`.

## Multi-head attention

One attention head can learn one kind of relationship.

Multiple heads run in parallel so the model can learn several relationships at once.

For code-like text, different heads might learn rough signals such as:

- nearby character spelling
- indentation/newline patterns
- quote/string patterns
- names used earlier in the context

We do not manually assign those roles. Training discovers useful attention behavior.

## Transformer block

A GPT block has two main parts:

```text
causal self-attention
feed-forward MLP
```

In code, one block does roughly:

```python
x = x + self_attention(layer_norm(x))
x = x + feed_forward(layer_norm(x))
```

The `+` parts are residual connections.

## Residual connection

A residual connection adds a layer's output back to its input.

Instead of:

```text
x -> layer -> new_x
```

we do:

```text
x -> layer -> change
x + change -> new_x
```

This makes optimization easier because each layer can learn a useful adjustment instead of needing to rewrite the whole representation.

## LayerNorm

Layer normalization keeps each token representation numerically well-behaved.

It helps training stay stable, especially as we stack multiple Transformer blocks.

## Feed-forward network

Transformers still use MLPs.

Attention mixes information between positions. The feed-forward network then processes each position independently with nonlinear layers.

So the split is:

```text
attention: communicate across sequence positions
MLP: process each position's representation
```

## Why GPT predicts at every position

Given this input:

```text
local
```

The targets are shifted by one:

```text
input:  local
target: ocal?
```

More generally, every position predicts the next token.

The causal mask makes this valid because each position only uses earlier context.

## Tiny model settings

The script uses:

```python
BLOCK_SIZE = 64
N_EMBD = 64
N_HEAD = 4
N_LAYER = 2
```

Meaning:

- the model can see up to 64 previous characters
- each token representation has 64 numbers
- each Transformer block has 4 attention heads
- there are 2 Transformer blocks

This is tiny by modern standards, but it contains the same core architectural ideas as larger GPT models.

## Expected behavior

Because the corpus is very small, this model can overfit.

That is okay for this milestone. The purpose is to understand the architecture and verify that training, generation, and checkpointing work with self-attention.
