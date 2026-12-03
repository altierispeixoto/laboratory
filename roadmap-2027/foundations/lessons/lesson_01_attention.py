import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    return alt, mo, np, pd


@app.cell
def _(mo):
    mo.md(
        r"""
        # Foundations, lesson 1: why attention divides by $\sqrt{d_k}$

        $\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(QK^\top/\sqrt{d_k}+M\right)V$.
        If $q,k$ have i.i.d. unit-variance entries, $\mathrm{Var}(q\cdot k)=d_k$.
        The softmax Jacobian is $J=\mathrm{diag}(p)-pp^\top$.
        """
    )
    return


@app.cell
def _(np):
    rng = np.random.default_rng(0)

    def softmax(x):
        x = x - x.max(-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(-1, keepdims=True)

    def causal_attention(Q, K, V, scale=True):
        n, d = Q.shape
        s = Q @ K.T / (np.sqrt(d) if scale else 1.0)
        s = s + np.triu(np.full((n, n), -np.inf), k=1)
        P = softmax(s)
        return P @ V, P

    def jac_norm(p):
        return np.linalg.norm(np.diag(p) - np.outer(p, p))

    def entropy(p):
        p = p[p > 0]
        return -(p * np.log(p)).sum()

    return causal_attention, entropy, jac_norm, rng, softmax


@app.cell
def _(causal_attention, entropy, np, pd, rng):
    _n, _rows = 256, range(128, 256)
    _recs = []
    for _d in [8, 64, 512]:
        _Q, _K, _V = (rng.standard_normal((_n, _d)) for _ in range(3))
        for _scaled in (True, False):
            _, _P = causal_attention(_Q, _K, _V, scale=_scaled)
            _recs.append(
                {
                    "d_k": str(_d),
                    "softmax": "scaled by √d_k" if _scaled else "unscaled",
                    "mean entropy": float(np.mean([entropy(_P[i]) for i in _rows])),
                }
            )
    entropy_df = pd.DataFrame(_recs)
    entropy_df  # noqa: B018 (marimo displays the last expression)
    return (entropy_df,)


@app.cell
def _(alt, entropy_df):
    alt.Chart(entropy_df, title="Attention entropy vs width").mark_bar().encode(
        x=alt.X("d_k:N", title="d_k"),
        xOffset="softmax:N",
        y=alt.Y("mean entropy:Q", title="mean entropy (nats)"),
        color=alt.Color("softmax:N", title=None),
        tooltip=["d_k", "softmax", alt.Tooltip("mean entropy:Q", format=".2f")],
    )
    return


@app.cell
def _(jac_norm, np, pd, rng, softmax):
    _z = rng.standard_normal((2000, 128))
    _recs = []
    for _sigma in [0.1, 0.3, 1, 2, 3, 5, 8, 13, 22, 40, 64]:
        _P = softmax(_sigma * _z)
        _recs.append(
            {
                "logit std": _sigma,
                "mean ||J||": float(np.mean([jac_norm(p) for p in _P])),
                "mean max p": float(_P.max(-1).mean()),
            }
        )
    jac_df = pd.DataFrame(_recs)
    jac_df  # noqa: B018 (marimo displays the last expression)
    return (jac_df,)


@app.cell
def _(alt, jac_df):
    alt.Chart(jac_df, title="Softmax gradient rises, then collapses").mark_line(point=True).encode(
        x=alt.X("logit std:Q", scale=alt.Scale(type="log"), title="logit std (log scale)"),
        y=alt.Y("mean ||J||:Q", title="mean ‖J‖ (Frobenius)"),
        tooltip=[
            alt.Tooltip("logit std:Q"),
            alt.Tooltip("mean ||J||:Q", format=".3f"),
            alt.Tooltip("mean max p:Q", format=".2f"),
        ],
    )
    return


@app.cell
def _(mo):
    _L, _H, _dh, _b = 12, 12, 64, 2
    _per_tok = 2 * _L * _H * _dh * _b
    mo.md(
        f"**KV cache**, GPT-2 small in fp16: {_per_tok / 1024:.0f} KiB per token; "
        f"4096 tokens × batch 8 = {_per_tok * 4096 * 8 / 2**30:.2f} GiB of your 6 GB."  # noqa: RUF001
    )
    return


if __name__ == "__main__":
    app.run()
