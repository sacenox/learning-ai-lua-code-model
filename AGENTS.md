# Lua Code Model Learning Project

## Purpose

This folder is for a first hands-on language-model project: a tiny GPT-style model focused on Lua code and Lua documentation.

The goal is **learning**, not producing a useful coding assistant.

We want to build a codebase that can be studied, modified, and experimented with by a software engineer who is new to AI/ML engineering.

## High-level objective

Train a small autoregressive language model on a focused Lua corpus and use it for simple code/documentation continuation experiments.

The project should teach, through code:

- dataset collection and cleaning
- train/validation splits
- tokenization
- next-token prediction
- transformer/GPT architecture basics
- training loops
- loss and perplexity
- sampling/generation
- overfitting and evaluation
- practical experiment tracking

## Scope

Initial scope:

- Single language: **Lua**
- Small model
- Small dataset
- Local-first workflow
- Clear, readable code over maximum performance
- Prefer simple implementations before abstractions

Out of scope for the first phase:

- Building a generally useful coding assistant
- Training a large model
- Distributed training
- RLHF/RLAIF
- Tool use / agent behavior
- Multi-language datasets
- Massive web-scale scraping

## Likely data sources

Start with high-quality, legally usable Lua material such as:

- Lua reference manual
- official Lua documentation
- official examples, where available
- small curated Lua source files from permissive open-source projects

Before adding any dataset, record:

- source URL or repository
- license
- what was included
- what was excluded
- any cleaning/filtering performed

Avoid generated, vendored, minified, obfuscated, or low-quality code.

## Preferred implementation approach

Start with a minimal educational implementation inspired by `nanoGPT`:

1. Build a tiny character-level or byte-level baseline first.
2. Train on a very small Lua corpus.
3. Verify the full pipeline end to end.
4. Add better tokenization later if useful.
5. Keep the code readable and heavily commented where concepts are new.

Use PyTorch unless we explicitly decide otherwise.

## Python and package management

Use `uv` for Python environment and package management.

Do not install new Python packages, system packages, frameworks, or tooling without explicit user approval first. When proposing a dependency, explain what it is for and why the project needs it.

## Working style for future agents

When working in this folder:

- Read this `AGENTS.md` first.
- Keep changes small and explainable.
- Prefer incremental milestones over large rewrites.
- Do not assume the user already knows ML terminology; explain key concepts briefly.
- When adding code, favor clarity over cleverness.
- When adding dependencies, explain why they are needed.
- Ask before downloading large datasets or model weights.
- Ask before introducing Hugging Face, Lightning, WandB, or other larger frameworks.
- Preserve this as a learning codebase, not just a training script dump.

## Suggested first milestones

1. Create a minimal Python project structure.
2. Add scripts to download or manually ingest Lua documentation.
3. Build a simple text dataset file.
4. Implement a character-level tokenizer.
5. Implement a tiny GPT model in PyTorch.
6. Train until it overfits a tiny sample.
7. Train on the initial Lua corpus.
8. Add a simple sampling script.
9. Write notes explaining what each part does.

## Success criteria for the first adventure

We should be able to run a local command that:

1. prepares a small Lua training corpus,
2. trains a tiny model,
3. saves a checkpoint,
4. generates Lua-like text from a prompt,
5. and leaves behind clear notes explaining what happened.
