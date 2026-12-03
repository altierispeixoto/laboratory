# What to know before the attention head

There are eight building blocks, in dependency order. For each one: what attention uses it for, a 2-minute self-test, and roughly how long it takes if the self-test fails. Do the self-tests first, so you only study what you need.

| # | Topic | What attention uses it for | Self-test | Time if new |
|---|---|---|---|---|
| 1 | **Vectors, dot product, matrix multiply** | q·k is a similarity score, and QKᵀ computes every pair at once | Why is QKᵀ for n tokens an n×n matrix, and what does entry (i, j) mean? | 2 h |
| 2 | **Embeddings** | Tokens become vectors, and directions in that space carry meaning | Why can't we feed token IDs (integers) straight into a network? | 1 h |
| 3 | **Linear layer, nonlinearity, MLP** | Q, K and V are each a learned linear map of the token vector, and each Transformer block ends with an MLP | Write y = Wx + b for a layer mapping 768 dims to 64. What is the shape of W? | 2 h |
| 4 | **Derivatives, gradient, chain rule, Jacobian** | Training is following the gradient; backprop is the chain rule. *Lesson 0* | Lesson 0's check questions | lesson 0 |
| 5 | **Softmax and probability basics** | Attention weights are a softmax: nonnegative, summing to 1 | Why subtract max(z) before exponentiating, and why doesn't it change the answer? | 1 h |
| 6 | **Entropy and cross-entropy** | Entropy measures how spread attention is. Cross-entropy is the loss every LLM is trained on. *Lesson 0* | What's the cross-entropy loss if the model gives the correct next token probability 0.25? | lesson 0 |
| 7 | **Gradient descent and backprop as a process** | Without this you can't reason about why √d_k or normalisation matter | Explain what `loss.backward()` and `optimizer.step()` each do, in one sentence each | 3 to 5 h |
| 8 | **Normalisation and residual connections** | They make deep stacks of attention trainable | Why does adding the input back (x + f(x)) help gradients flow through 24 layers? | 1 h |

## The path I'd take

Three resources, all verified, all free:

1. **3Blue1Brown, *Essence of Linear Algebra*** (Grant Sanderson), chapters 1 to 4 and 9 (vectors, linear maps, matrix multiply, dot product). Watch only if self-test 1 fails. It's the best geometric intuition there is, and the dot-as-projection picture is exactly what q·k does.

2. **Karpathy, [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html), lecture 1 (micrograd, about 2.5 hours).** This is the key one. You build a tiny autograd engine by hand, so the chain rule, gradients and backprop become code you've written, not formulas. Then do makemore part 2 (MLP and embeddings) for topics 2, 3 and 6.
   - **What to focus on:** the `_backward` closures, and why gradients accumulate with `+=`.
   - **Our rule:** do the coding in a marimo notebook with Altair plots, not his Jupyter setup.

3. **3Blue1Brown, [*Attention in transformers, step-by-step*](https://www.3blue1brown.com/lessons/attention)** (Deep Learning chapter 6, April 2024, about 26 minutes). Watch it right before lesson 1 as the visual version, and the chapter before it for embeddings.

## Realistic plan for your 7 hours a week

- **Week 1:**
  - lesson 0 (Jacobian, entropy)
  - micrograd in a marimo notebook
  - self-tests 1, 2, 3 and 5
- **Week 2:**
  - makemore part 2, which covers embeddings, MLP and cross-entropy
  - the 3Blue1Brown attention chapter
  - lesson 1 and its build
- Normalisation and residuals (topic 8) I'll teach as lesson 2, right after attention, because they only make sense once you've seen a stack of attention layers.

This pushes the foundations spine about one week later. That's the right trade: attention built on a shaky base gets forgotten.
