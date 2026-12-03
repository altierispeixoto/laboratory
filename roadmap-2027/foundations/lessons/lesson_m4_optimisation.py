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
        # Math for ML, M4: optimisation

        **Self-test (skip the lesson if all three are easy):**
        1. Gradient descent on $f(x)=\tfrac{a}{2}x^2$ with step size $\eta$. For which $\eta$ does it converge?
        2. Why do we use mini-batches instead of the whole dataset for each step?
        3. In one sentence each: what do momentum and Adam add to plain gradient descent?

        ## 1. Gradient descent and the step size
        $x_{t+1}=x_t-\eta\nabla f(x_t)$. On $f(x)=\tfrac a2x^2$ this is $x_{t+1}=(1-\eta a)\,x_t$:
        a geometric sequence. It converges when $|1-\eta a|<1$, i.e. $0<\eta<2/a$. Below $1/a$ it creeps
        monotonically; between $1/a$ and $2/a$ it overshoots and oscillates; above $2/a$ it diverges.
        Here $a$ is the curvature (the second derivative). On a real loss, the sharpest direction sets the
        largest stable learning rate. EE intuition: it's a first-order discrete-time system with pole $1-\eta a$.
        """
    )
    return


@app.cell
def _(mo):
    lr = mo.ui.slider(0.05, 1.1, step=0.05, value=0.3, label="learning rate η (curvature a = 2, so 2/a = 1.0)")
    lr
    return (lr,)


@app.cell
def _(alt, lr, np, pd):
    _a, _x, _rows = 2.0, 1.5, []
    for _t in range(25):
        _rows.append({"step": _t, "x": _x})
        _x = _x - lr.value * _a * _x
    _df = pd.DataFrame(_rows)
    _pole = 1 - lr.value * _a
    _verdict = "diverges" if abs(_pole) >= 1 else ("oscillates, converges" if _pole < 0 else "converges smoothly")
    alt.Chart(_df, title=f"pole 1 − ηa = {_pole:.2f}: {_verdict}").mark_line(point=True).encode(
        x="step:Q",
        y=alt.Y("x:Q", scale=alt.Scale(domain=[-3, 3], clamp=True)),
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Ill-conditioning and momentum
        Real losses curve very differently in different directions. On $f(x,y)=\tfrac12(x^2+25y^2)$ the steep $y$
        direction limits $\eta<2/25$, so progress along the shallow $x$ direction is painfully slow and the path zigzags.
        The ratio of largest to smallest curvature (here 25) is the **condition number**.

        **Momentum** keeps a running velocity $v\leftarrow\beta v+\nabla f$, $x\leftarrow x-\eta v$: the zigzags
        cancel and the consistent direction accumulates. **Adam** goes further and divides each coordinate's step by
        a running estimate of its gradient magnitude, so steep and shallow directions get comparable steps.
        It's the default optimiser for Transformers.
        """
    )
    return


@app.cell
def _(alt, np, pd):
    _H = np.array([1.0, 25.0])

    def _grad(p):
        return _H * p

    _start = np.array([-4.0, 1.0])
    _paths = []

    def _run(name, step_fn, n=40):
        p, state = _start.copy(), {}
        for t in range(n):
            _paths.append({"method": name, "step": t, "x": p[0], "y": p[1]})
            p = step_fn(p, state, t)

    def _gd(p, s, t):
        return p - 0.075 * _grad(p)

    def _mom(p, s, t):
        s["v"] = 0.8 * s.get("v", 0) + _grad(p)
        return p - 0.02 * s["v"]

    def _adam(p, s, t, lr=0.3, b1=0.9, b2=0.999, eps=1e-8):
        g = _grad(p)
        s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
        s["v"] = b2 * s.get("v", 0) + (1 - b2) * g**2
        mh, vh = s["m"] / (1 - b1 ** (t + 1)), s["v"] / (1 - b2 ** (t + 1))
        return p - lr * mh / (np.sqrt(vh) + eps)

    _run("gradient descent", _gd)
    _run("momentum", _mom)
    _run("Adam", _adam)
    paths_df = pd.DataFrame(_paths)
    _g = np.linspace(-4.5, 4.5, 46)
    _X, _Y = np.meshgrid(_g, np.linspace(-1.5, 1.5, 31))
    _bg = pd.DataFrame({"x": _X.ravel(), "y": _Y.ravel(), "f": (0.5 * (_X**2 + 25 * _Y**2)).ravel()})
    _heat = (
        alt.Chart(_bg)
        .mark_circle(size=60, opacity=0.25)
        .encode(
            x="x:Q",
            y="y:Q",
            color=alt.Color("f:Q", scale=alt.Scale(scheme="greys"), legend=None),
        )
    )
    _lines = (
        alt.Chart(paths_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-4.5, 4.5])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-1.5, 1.5])),
            color="method:N",
            order="step:Q",
            tooltip=["method", "step"],
        )
    )
    (_heat + _lines).properties(width=560, height=260, title="40 steps on f = ½(x² + 25y²), minimum at (0, 0)")
    return (paths_df,)


@app.cell
def _(mo, np, paths_df):
    _final = paths_df[paths_df.step == paths_df.step.max()].set_index("method")
    _d = {m: float(np.hypot(r.x, r.y)) for m, r in _final.iterrows()}
    mo.md("Distance from the minimum after 40 steps: " + ", ".join(f"**{m}** {v:.3f}" for m, v in _d.items()))
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Stochastic gradients
        The true gradient averages over the whole dataset. A mini-batch of $B$ examples gives an unbiased estimate
        whose noise shrinks like $1/\sqrt B$ (M3: variances of independent terms add). Cheaper steps, a bit of noise,
        and the noise even helps escape sharp minima. Batch size and learning rate are coupled: bigger batches tolerate
        bigger steps.

        ## 4. Why fp16 on your RTX 2060 needs loss scaling
        fp16 can't represent magnitudes below about $6\times10^{-8}$; they flush to zero. Many gradients in a deep network
        are that small, so they silently vanish. **Loss scaling** multiplies the loss by a large factor (say $2^{16}$)
        before backprop, so gradients land in fp16's range, then divides the update back in fp32. PyTorch's `GradScaler`
        does this for you. bf16 has fp32's exponent range and doesn't need it, but your Turing GPU doesn't support bf16.
        """
    )
    return


@app.cell
def _(mo, np):
    _g = np.array([3e-9, 2e-8, 1e-6, 1e-4], dtype=np.float32)
    _plain = _g.astype(np.float16)
    _scaled = (_g * 2**16).astype(np.float16).astype(np.float32) / 2**16
    _lines = "\n".join(
        f"| {a:.0e} | {float(b):.2e} | {float(c):.2e} |" for a, b, c in zip(_g, _plain, _scaled, strict=True)
    )
    mo.md(
        "| true gradient | stored in fp16 | fp16 with loss scale 2^16 |\n|---|---|---|\n"
        + _lines
        + "\n\nWithout scaling, the two smallest gradients become 0 or lose most of their precision. With scaling they survive."
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Check questions
        1. On $f=\tfrac12(x^2+25y^2)$, what is the largest stable learning rate for plain gradient descent, and how many steps would the $x$ coordinate need to shrink by $100\times$ at that rate?
        2. Why does Adam's per-coordinate division help on this bowl, and why might it hurt generalisation compared with SGD with momentum on some problems? (Say what you know; we'll revisit.)
        3. Your fp16 training loss suddenly becomes NaN. Name two causes, one related to loss scaling.
        """
    )
    return


if __name__ == "__main__":
    app.run()
