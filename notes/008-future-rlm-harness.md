# Future experiment: RLM-style harness

This is a reminder for a much later experiment inspired by the Recursive Language Models paper.

## Idea

Build a small educational harness around one of our Lua language models or a stronger external/local model where:

```text
large input corpus lives outside the model context
model/sampler receives metadata and selected snippets
code handles chunking, looping, storage, and aggregation
semantic work happens through model calls
```

The point is to explore the systems idea:

```text
do not load everything into the model context;
keep a handle to the data and process it in chunks
```

## Possible toy version

Use a Lua corpus or documentation bundle and ask questions like:

- find sections about tables/metatables
- summarize all examples of functions
- collect idioms from many small Lua files
- compare generated summaries from chunked vs direct prompts

## Learning goals

- understand context windows as limited working memory
- practice chunking and map/reduce-style processing
- separate exact code operations from fuzzy model calls
- see where recursion/sub-calls help or become expensive
- connect classic software memory-management intuition to modern LLM systems

This is intentionally a future milestone. We should first keep improving the basic training, sampling, evaluation, and distillation experiments.
