Yes. Jacobian and entropy coming up as new is the signal: your EE degree covered this material, but it has faded or was taught in a different language. Don't redo a full algebra and calculus course, though. That's 100+ hours, and most of it never appears in ML. Do a targeted recap of what ML actually uses, each piece tied to where you'll meet it in the plan.

**Math for ML recap: 4 lessons, about 8 to 10 hours, as marimo notebooks with Altair, in the repo**

| Lesson | Contents | Where it shows up |
|---|---|---|
| M1. Linear algebra for ML | vectors and the dot product as projection; matrices as linear maps; shapes and broadcasting; norms; rank, eigenvectors and SVD | attention (QKᵀ); LoRA is literally a low-rank matrix update (Block 1); PCA and embeddings |
| M2. Multivariable calculus | partial derivatives, gradient, Jacobian (builds on lesson 0); chain rule through compositions; derivatives of a linear layer and of softmax plus cross-entropy | backprop, every training loop |
| M3. Probability | random variables, expectation and variance (the √d_k argument is a variance calculation); Gaussian; maximum likelihood, and why it *is* cross-entropy minimisation; odds and log-odds (logits as evidence, Bayes in log-odds form) | the LLM loss, GRPO advantages (Block 1), noisy labels (Block 3) |
| M4. Optimisation | gradient descent and learning rate; convex vs non-convex; SGD and mini-batches; momentum and Adam intuition | every training run, and why fp16 on your 2060 needs loss scaling |

Each lesson starts with a 5-minute self-test. If you pass it, skip the lesson.

**Reference book:** [Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*](https://mml-book.com) (Cambridge, 2020), with a free PDF for personal use. It's the best single book for exactly this scope. Use only chapters 2 to 7:
- ch. 2 and 4: linear algebra and SVD
- ch. 5: vector calculus, where the gradients of matrices section is gold
- ch. 6: probability
- ch. 7: optimisation

Read it as a reference when a lesson's self-test fails, not cover to cover.

**Where it goes in the order:** M1 and M2 replace prerequisite topics 1, 3 and 4, together with lesson 0. M3 and M4 sit alongside micrograd. The foundations spine moves about one more week, so attention (lesson 1) lands in early January. I think that's the right call: you'll reuse this math in every quarter.
