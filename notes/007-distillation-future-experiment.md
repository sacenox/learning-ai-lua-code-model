# Future experiment: distilling a Lua model

This is a note for a future learning experiment we want to do after the basic Lua GPT pipeline is comfortable.

## Big idea

Distillation means training a smaller **student** model to imitate a stronger **teacher** model.

For this project, a fun version would be:

```text
larger Lua GPT teacher -> smaller Lua GPT student
```

The goal is not to build a production model. The goal is to learn what extra information a teacher can provide and whether a small model can become better by copying a bigger one.

## Why this is interesting

Normal next-token training only tells the model the one token that actually appeared in the dataset.

Example:

```lua
local x =
```

The dataset may say the next token is `1`, but other continuations could also make sense:

```lua
nil
{}
function()
"hello"
```

A teacher model can provide a softer probability distribution over many possible next tokens. That can teach the student about what is plausible, not just what happened once.

## Possible experiment plan

1. Train a slightly larger character-level Lua GPT as the teacher.
2. Train a smaller Lua GPT normally as a baseline student.
3. Train another same-size student with an additional distillation loss.
4. Compare the normal student against the distilled student.

Things to compare:

- validation loss
- perplexity
- generated Lua-like samples
- model size
- training speed
- inference speed
- whether syntax looks more coherent

## Conceptual loss

The student can learn from two signals:

```text
student_loss = real_dataset_loss + teacher_imitation_loss
```

Where:

- `real_dataset_loss` teaches the student to predict the real corpus text
- `teacher_imitation_loss` teaches the student to match the teacher's next-token probabilities

## Questions to explore

- Does distillation help a very small model learn Lua syntax faster?
- Does it improve validation loss, or only generation quality?
- Does a student copy the teacher's mistakes?
- How much bigger does the teacher need to be before distillation helps?
- Is it better to use only teacher probabilities, only real labels, or a mixture?
- What happens if the teacher is overfit to the tiny corpus?

## Keep in mind

Distillation is not magic. A tiny student still has limited capacity. The experiment is valuable even if the result is "no improvement", because we will learn how teacher/student training works in practice.
