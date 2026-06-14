# First dataset pipeline

A language model cannot read text directly. First, we turn text into numbers.

For this first milestone, we use a **character-level tokenizer**:

- each unique character in the corpus gets an integer ID
- encoding means `text -> list[int]`
- decoding means `list[int] -> text`

Example idea:

```text
"lua" -> [12, 20, 3]
```

The exact numbers do not matter. What matters is that the same vocabulary is used consistently.

## Why split into train and validation?

The model learns from the **training** split.

The **validation** split is held back so we can ask, "Does the model only memorize the training text, or is it learning patterns that also help on text it did not train on?"

For the tiny first corpus, overfitting is expected and useful. It proves that the data path, model, loss, optimizer, checkpointing, and sampling all work before we scale up.

## Files produced by the preparation script

Running `prepare_tiny_corpus.py` creates:

- `tiny_train.txt` / `tiny_val.txt`: readable text splits
- `tiny_train_ids.txt` / `tiny_val_ids.txt`: token IDs for model training
- `tiny_vocab.json`: the character vocabulary
- `tiny_metadata.json`: counts and paths for quick inspection
