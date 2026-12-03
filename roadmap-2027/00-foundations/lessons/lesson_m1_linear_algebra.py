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
        # Math for ML, M1: linear algebra

        **Self-test (5 minutes; skip the lesson if all three are easy):**
        1. $Q$ is $n\times d$ and $K$ is $n\times d$. What is the shape of $QK^\top$, and what is entry $(i,j)$?
        2. A $768\times768$ weight matrix is updated by $\Delta W = BA$ with $B$ of shape $768\times8$ and $A$ of shape $8\times768$. How many numbers does the update store, and what is its maximum rank?
        3. If $\lVert a\rVert=\lVert b\rVert=1$ and $a\cdot b=0$, what is the angle between them?

        ## 1. The dot product is a similarity score
        $a\cdot b=\sum_i a_ib_i=\lVert a\rVert\,\lVert b\rVert\cos\theta$.
        Geometrically it's the length of $a$'s projection onto $b$, scaled by $\lVert b\rVert$.
        Large and positive means the vectors point the same way; zero means they're orthogonal.
        In attention, $q_i\cdot k_j$ asks how well token $j$'s key matches token $i$'s query.
        Dividing by the norms gives **cosine similarity**, the standard way to compare embeddings.
        """
    )
    return


@app.cell
def _(mo):
    angle = mo.ui.slider(0, 180, step=5, value=45, label="angle between a and b (degrees)")
    angle
    return (angle,)


@app.cell
def _(alt, angle, mo, np, pd):
    _t = np.deg2rad(angle.value)
    _a = np.array([1.0, 0.0])
    _b = np.array([np.cos(_t), np.sin(_t)]) * 0.8
    _proj = (_a @ _b) * _a
    _df = pd.DataFrame(
        [
            {"name": "a", "x": 0, "y": 0, "x2": _a[0], "y2": _a[1]},
            {"name": "b", "x": 0, "y": 0, "x2": _b[0], "y2": _b[1]},
            {"name": "projection of b on a", "x": 0, "y": -0.03, "x2": _proj[0], "y2": -0.03},
        ]
    )
    _chart = (
        alt.Chart(_df)
        .mark_rule(strokeWidth=4)
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-1.1, 1.1])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-0.2, 1.1])),
            x2="x2",
            y2="y2",
            color="name:N",
        )
        .properties(width=360, height=220)
    )
    mo.vstack([_chart, mo.md(f"a·b = **{_a @ _b:.3f}**, cosine similarity = **{np.cos(_t):.3f}**")])
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. A matrix is a linear map
        $y=Wx$ sends every input vector to an output vector. Lines stay lines and the origin stays put.
        Read the columns of $W$ as where the basis vectors land. A linear layer $y=Wx+b$ is this map plus a shift.
        Q, K and V in attention are three such maps of the same token vector.

        Drag the sliders to see a 2×2 matrix bend the unit grid.
        """
    )
    return


@app.cell
def _(mo):
    w11 = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="W[0,0]")
    w12 = mo.ui.slider(-2, 2, step=0.1, value=0.5, label="W[0,1]")
    w21 = mo.ui.slider(-2, 2, step=0.1, value=0.0, label="W[1,0]")
    w22 = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="W[1,1]")
    mo.hstack([w11, w12, w21, w22])
    return w11, w12, w21, w22


@app.cell
def _(alt, mo, np, pd, w11, w12, w21, w22):
    _W = np.array([[w11.value, w12.value], [w21.value, w22.value]])
    _rows = []
    for _k, _c in enumerate(np.linspace(-1, 1, 5)):
        for _s in np.linspace(-1, 1, 21):
            for _kind, _p in (("vertical", (_c, _s)), ("horizontal", (_s, _c))):
                for _grid, _v in (("before", np.array(_p)), ("after", _W @ np.array(_p))):
                    _rows.append({"grid": _grid, "line": f"{_kind}{_k}", "x": _v[0], "y": _v[1], "order": _s})
    _df = pd.DataFrame(_rows)
    _chart = (
        alt.Chart(_df)
        .mark_line()
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-3, 3])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-3, 3])),
            detail="line:N",
            order="order:Q",
            color=alt.Color("grid:N", sort=["before", "after"]),
        )
        .properties(width=360, height=360)
    )
    mo.vstack(
        [_chart, mo.md(f"det(W) = **{np.linalg.det(_W):.2f}** (area scaling; 0 means the map flattens the plane)")]
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Shapes are the whole game
        Matrix multiply $(m\times k)(k\times n)\to(m\times n)$: inner dimensions must match.
        For attention with $n$ tokens and head size $d$: $Q,K,V\in\mathbb{R}^{n\times d}$,
        so $QK^\top\in\mathbb{R}^{n\times n}$ (every query against every key) and
        $\mathrm{softmax}(\cdot)V\in\mathbb{R}^{n\times d}$. In code there are extra batch and head axes:
        `(batch, heads, n, d) @ (batch, heads, d, n)`. Most bugs you'll write are shape bugs, so check shapes first.
        """
    )
    return


@app.cell
def _(mo, np):
    _rng = np.random.default_rng(0)
    _x = _rng.standard_normal((2, 4, 10, 16))  # batch, heads, tokens, head dim
    _scores = _x @ _x.swapaxes(-1, -2)
    mo.md(
        f"`(2, 4, 10, 16) @ (2, 4, 16, 10)` gives **{_scores.shape}**: one 10×10 score matrix per batch item and head."
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4. Rank, SVD and why LoRA works
        Every matrix factors as $W=U\Sigma V^\top$ (singular value decomposition), with singular values
        $\sigma_1\ge\sigma_2\ge\dots\ge0$ on the diagonal of $\Sigma$. Keeping the top $r$ gives the best rank-$r$
        approximation of $W$ (Eckart–Young). The **rank** is the number of nonzero $\sigma$'s: how many independent
        directions the map really uses.

        **LoRA** (Block 1) bets that the *change* a fine-tune needs is low rank: $\Delta W=BA$ with
        $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times k}$. That stores $r(d+k)$ numbers instead of $dk$.
        Below: a matrix with a low-rank structure plus noise, and how fast the error drops as $r$ grows.
        """
    )
    return


@app.cell
def _(np, pd):
    _rng = np.random.default_rng(1)
    _d = 256
    _true = _rng.standard_normal((_d, 8)) @ _rng.standard_normal((8, _d))  # rank 8
    _W = _true + 0.5 * _rng.standard_normal((_d, _d))
    _U, _S, _Vt = np.linalg.svd(_W)
    _recs = []
    for _r in [1, 2, 4, 6, 8, 12, 16, 32, 64, 128]:
        _approx = (_U[:, :_r] * _S[:_r]) @ _Vt[:_r]
        _recs.append(
            {
                "rank r": _r,
                "relative error": float(np.linalg.norm(_W - _approx) / np.linalg.norm(_W)),
                "params as % of full": 100 * _r * 2 * _d / _d**2,
            }
        )
    svd_df = pd.DataFrame(_recs)
    svd_df
    return (svd_df,)


@app.cell
def _(alt, svd_df):
    alt.Chart(svd_df, title="Rank-r approximation: error falls fast until r = 8, the true rank").mark_line(
        point=True
    ).encode(
        x=alt.X("rank r:Q", scale=alt.Scale(type="log", base=2)),
        y=alt.Y("relative error:Q"),
        tooltip=[
            "rank r",
            alt.Tooltip("relative error:Q", format=".3f"),
            alt.Tooltip("params as % of full:Q", format=".1f"),
        ],
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Failure modes in practice
        - **Silent broadcasting:** NumPy and PyTorch will happily add a $(n,1)$ to a $(1,n)$ and give you $(n,n)$. Assert shapes.
        - **Ill-conditioning:** when $\sigma_1/\sigma_{\min}$ is huge, small input noise causes large output changes and training gets unstable.
        - **Rank collapse:** in very deep attention stacks without residual connections, token representations can collapse toward a rank-1 matrix (all tokens look the same). Residuals prevent it; you'll see this in lesson 2.

        ## Check questions
        1. For a $4096\times4096$ layer, how many parameters does LoRA with $r=16$ train, as a percentage of the full matrix?
        2. Why does the error curve above stop improving much after $r=8$, and what is the remaining error made of?
        3. $W$ is $3\times3$ with $\det W=0$. What does it do to some nonzero input vector, and what is its maximum rank?
        """
    )
    return


if __name__ == "__main__":
    app.run()
