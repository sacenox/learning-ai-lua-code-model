# Bigram model and first PyTorch training loop

The next goal is to train a tiny model that predicts the next character.

This is not GPT yet. It is a **bigram language model**:

```text
current token -> next token
```

If the text is:

```text
local
```

then the training pairs include:

```text
l -> o
o -> c
c -> a
a -> l
```

Because it only sees one character of context, it cannot understand longer patterns. That limitation is useful: it lets us learn the training loop before learning Transformers.

## Tensor

A **tensor** is PyTorch's main data container.

You can think of it as a number, list, matrix, or higher-dimensional grid of numbers:

```text
scalar:  7
vector:  [1, 2, 3]
matrix:  [[1, 2], [3, 4]]
3D:      a batch of matrices
```

Our token IDs become tensors because neural networks operate on numeric arrays, not Python strings.

In the training script:

```python
train_data = torch.tensor(ids, dtype=torch.long)
```

`dtype=torch.long` means integer IDs. PyTorch embedding layers expect integer token IDs.

## Batch

Training on one example at a time is slow and noisy. A **batch** groups many examples together.

Our batch shape is:

```text
batch_size x block_size
```

With:

```python
BATCH_SIZE = 32
BLOCK_SIZE = 32
```

we feed the model 32 short chunks of 32 characters each.

## Inputs and targets

For next-character prediction, the target is the input shifted by one character.

Example:

```text
input:  local functio
target: ocal function
```

At every position, the model guesses the next character.

## Parameters / weights

A neural network contains trainable numbers called **parameters** or **weights**.

In this bigram model, the trainable parameter is one table:

```text
vocab_size x vocab_size
```

Our tiny vocabulary has 51 characters, so the model has:

```text
51 x 51 = 2601 parameters
```

Each row means:

```text
if the current character is X, what scores should we give possible next characters?
```

## Logits

**Logits** are raw prediction scores before they become probabilities.

For one input token, the model outputs one score for every possible next token.

If the vocabulary size is 51, each prediction has 51 logits.

Higher logit = the model currently thinks that next token is more likely.

## Softmax

During generation, we turn logits into probabilities with **softmax**.

Softmax converts arbitrary scores like:

```text
[2.0, 0.5, -1.0]
```

into probabilities that add up to 1.

Then we sample from those probabilities to choose the next character.

## Loss

**Loss** is the number we want training to minimize.

Here we use cross-entropy loss. It answers:

```text
How surprised was the model by the correct next token?
```

Lower is better.

A randomly initialized model usually starts with loss near:

```text
ln(vocab_size)
```

For 51 characters, that is about 3.93.

## Gradient

A **gradient** tells each parameter which direction would reduce the loss.

PyTorch computes gradients with:

```python
loss.backward()
```

This is backpropagation.

## Optimizer

An **optimizer** updates model parameters using gradients.

The script uses:

```python
torch.optim.AdamW
```

The basic training rhythm is:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Meaning:

1. clear old gradients
2. compute new gradients from the current batch
3. adjust parameters to reduce loss

## Checkpoint

A **checkpoint** is a saved training artifact.

Our checkpoint includes:

- model weights
- vocabulary
- hyperparameters
- final train/validation loss

It is written to:

```text
checkpoints/bigram_tiny.pt
```

This lets us reload the trained model later without retraining from scratch.

## Why this model will generate weird text

The bigram model only knows one-character transitions.

It may learn that:

```text
l is often followed by o
n is often followed by d
```

But it cannot know that `function` should end with `end`, or that parentheses should match. That requires longer context and a more powerful architecture.

This is expected. The point is to learn the mechanics first.
