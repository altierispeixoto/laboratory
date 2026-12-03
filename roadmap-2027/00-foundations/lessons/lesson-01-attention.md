# Foundations, lesson 1: attention from first principles

## Problem
We need to turn a sequence of n token vectors into contextual vectors, where token i can draw on any earlier token j.
- **RNNs** pass information through a chain, so the path from j to i has length i − j and the computation is sequential.
- **Attention** makes every path length 1 and fully parallel. The price is O(n²) compute and memory in sequence length.

## Intuition
Attention is a differentiable dictionary lookup. Equivalently, it is a Nadaraya–Watson kernel smoother whose kernel is learned.
1. Each token emits a **query** (what I'm looking for), a **key** (what I contain) and a **value** (what I hand over).
2. The output for token i is a weighted average of the values, with weights given by how well q_i matches each k_j.

## Math
Attn(Q, K, V) = softmax(QKᵀ / √d_k + M) V

- **Mask M:** −∞ above the diagonal (causal), so token i sees only positions j ≤ i.
- **Why √d_k:** if the entries of q and k are i.i.d. with mean 0 and variance 1, then q·k = Σ q_t k_t has variance d_k. Without scaling, the logit spread grows like √d_k, so the softmax gets peakier as the model gets wider. Dividing by √d_k fixes the logit variance at 1, whatever the width.
- **Why peaky is bad:** the Jacobian of the softmax is J = diag(p) − ppᵀ, and its behaviour is not monotone in the logit scale.
  - **Tiny logits:** p is uniform, J is small, and attention can't discriminate between keys.
  - **Moderate logits:** gradient is largest.
  - **Huge logits:** p is nearly one-hot, J tends to 0, and the gradient vanishes. Only the winning key gets any learning signal.

## Worked example (`lesson_01_attention.py`, a marimo notebook with Altair charts; from the repo root, open with `uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_01_attention.py`)
Averaged over rows that see 129 to 255 keys:

| d_k | var(q·k) | entropy, scaled | entropy, unscaled | max p, unscaled |
|---|---|---|---|---|
| 8 | 8.5 | 4.73 | 2.64 | 0.35 |
| 64 | 63.7 | 4.76 | 0.72 | 0.75 |
| 512 | 616.7 | 4.74 | 0.23 | 0.90 |

With scaling, entropy stays flat as d_k grows. Without it, the attention collapses onto one key.

Sweeping the logit scale over 128 keys:

| logit std | mean ‖J‖ | mean max p |
|---|---|---|
| 0.1 | 0.088 | 0.01 |
| 1 | 0.136 | 0.07 |
| 3 | 0.297 | 0.42 |
| 8 | 0.227 | 0.77 |
| 22 (≈ √512, unscaled) | 0.106 | 0.91 |
| 64 | 0.040 | 0.97 |

Note the trap. ‖J‖ peaks around a logit std of 3, so "scaling maximises the gradient" is false. What scaling buys is an initial logit scale that doesn't depend on width. The model then learns how sharp to make each head, rather than starting in the collapsed regime.

## Failure modes and production
- **Entropy collapse in practice.** Training instabilities in large models often show up as attention logits that grow without bound. Mitigations include QK-norm (normalising q and k) and logit soft-capping. A good radar item.
- **Attention sinks.** Heads park probability mass on the first token, because the softmax must sum to 1 and sometimes the right answer is "attend to nothing".
- **Quadratic memory.** FlashAttention never materialises the n×n matrix. It needs Ampere or newer, so on your 2060 we use PyTorch SDPA.
- **KV cache.** At inference each token stores K and V for every layer and head:
  - bytes per token = 2 · L · H · d_head · bytes.
  - GPT-2 small in fp16 is 36 KiB per token. 4096 tokens × batch 8 = 1.12 GiB, already a fifth of your GPU.
  - This arithmetic is the core of vLLM's PagedAttention in Block 4.

## Your build for this week (~3 h)
In `roadmap-2027/00-foundations/`, as a marimo notebook with Altair for any plots:
1. Implement a causal multi-head attention module in PyTorch.
2. Test it against `torch.nn.functional.scaled_dot_product_attention` (outputs equal to 1e-5).
3. Add a KV cache and test that incremental decoding gives the same output as a full forward pass.

The guided path is Karpathy's "Let's build GPT" (2023): watch the self-attention part (about the first hour), then write your own version without looking.

## Check questions
1. Show that the full Jacobian of the softmax is J = diag(p) − ppᵀ. Then explain why J·1 = 0, and what that implies about adding a constant to every logit in a row.
2. Multi-query attention shares one K/V head across all query heads. Using the formula above, by what factor does it shrink the KV cache for a model with H = 12? What modelling capacity does it give up?
3. The scaling argument assumed q and k have unit variance at initialisation. After training, that's false. Name the mechanism in a standard pre-LN Transformer that keeps logit scale under control, and say why it can fail.
