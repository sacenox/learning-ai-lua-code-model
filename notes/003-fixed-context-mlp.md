# Fixed-context MLP language model

The bigram model learned:

```text
current character -> next character
```

The fixed-context MLP learns:

```text
previous N characters -> next character
```

In our script, `N` is:

```python
CONTEXT_SIZE = 32
```

So the model gets 32 characters of context before making one prediction.

## Why this is smarter than bigram

A bigram model cannot tell the difference between these situations:

```text
loca
hea
playe
```

It only sees the final character.

The MLP can see a small phrase-like window:

```text
local function count_items(items)
```

That means it can learn short patterns such as:

```lua
local function
print(
self.health
end
```

It still does not understand Lua, but it has more evidence for each prediction.

## Embeddings

An embedding turns a token ID into a learned vector.

A token ID is just a label:

```text
42
```

A vector can store learned features:

```text
[0.12, -0.33, 0.91, ...]
```

In the MLP script:

```python
self.token_embedding_table = nn.Embedding(vocab_size, embedding_size)
```

With:

```python
EMBEDDING_SIZE = 32
```

Each character gets 32 learned numbers.

## Flattening the context

For one example, the embeddings have this shape:

```text
context_size x embedding_size
```

With our settings:

```text
32 x 32
```

The MLP wants one long input vector, so we flatten it:

```text
32 x 32 -> 1024
```

That flattened vector represents the whole fixed context window.

## Hidden layer

The model then uses a small neural network:

```text
flattened context -> Linear -> ReLU -> Linear -> logits
```

The first `Linear` layer mixes information from all positions in the context.

This is where the model can learn patterns like:

```text
if the context contains "functio", predict "n"
```

## ReLU

`ReLU` is an activation function.

It turns negative numbers into zero and leaves positive numbers alone:

```text
ReLU(-2.0) = 0
ReLU( 3.0) = 3
```

Why use it?

Without activation functions, stacking linear layers would still behave like one big linear layer. ReLU gives the model nonlinear behavior, which lets it learn more complex patterns.

## Output logits

The final layer returns one logit for each possible next character.

If the vocabulary has 51 characters, the output has 51 logits:

```text
logit for newline
logit for space
logit for "a"
...
```

Cross-entropy loss compares those logits to the correct next character.

## What changed from bigram training?

Bigram training examples looked like:

```text
input:  a
target: b
```

MLP examples look like:

```text
input:  previous 32 characters
target: next character
```

The training loop is still the same rhythm:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

So the important learning point is:

> The model architecture changed, but the basic training loop stayed almost identical.

## Limitation

The MLP has a fixed context size.

If something important happened 100 characters ago, and `CONTEXT_SIZE = 32`, the model cannot see it.

Also, flattening the context means the model has a separate learned use for each position. Position 1 and position 20 are treated as totally different input slots.

GPT handles this more flexibly with self-attention.

## What GPT will add later

GPT still uses:

```text
token IDs -> embeddings -> neural network -> logits -> loss
```

But its neural network is a Transformer.

The big new idea will be **attention**:

```text
which previous tokens matter most for this prediction?
```

That is why the learning ladder is:

```text
bigram -> fixed-context MLP -> tiny GPT
```
