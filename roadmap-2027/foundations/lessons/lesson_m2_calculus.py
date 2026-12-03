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
        # Math for ML, M2: multivariable calculus

        **Self-test (skip the lesson if all three are easy):**
        1. $f(x,y)=x^2+3xy$. What is $\nabla f$ at $(1,2)$?
        2. $y=\sigma(wx+b)$ with $\sigma$ the sigmoid. Write $\partial y/\partial w$ using the chain rule.
        3. For softmax followed by cross-entropy against a one-hot target $y$, what is the gradient with respect to the logits?

        ## 1. Partial derivatives and the gradient
        A partial derivative $\partial f/\partial x_j$ nudges one input and holds the rest fixed.
        Stack them and you get the **gradient** $\nabla f=(\partial f/\partial x_1,\dots,\partial f/\partial x_n)$,
        a vector that points in the direction of steepest increase. Its length is how steep.
        Gradient descent walks the other way: $x\leftarrow x-\eta\nabla f(x)$.

        For a vector-valued $f$, the gradients of the outputs stacked as rows form the **Jacobian** (lesson 0).

        Below: $f(x,y)=x^2+5y^2$, a stretched bowl. The arrows are $-\nabla f$, which always point downhill,
        and perpendicular to the contour lines.
        """
    )
    return


@app.cell
def _(alt, np, pd):
    _g = np.linspace(-2, 2, 41)
    _X, _Y = np.meshgrid(_g, _g)
    _surface = pd.DataFrame({"x": _X.ravel(), "y": _Y.ravel(), "f": (_X**2 + 5 * _Y**2).ravel()})
    _a = np.linspace(-1.6, 1.6, 7)
    _AX, _AY = np.meshgrid(_a, _a)
    _gx, _gy = 2 * _AX, 10 * _AY
    _scale = 0.25 / np.sqrt(_gx**2 + _gy**2 + 1e-9)
    _arrows = pd.DataFrame(
        {
            "x": _AX.ravel(),
            "y": _AY.ravel(),
            "x2": (_AX - _scale * _gx).ravel(),
            "y2": (_AY - _scale * _gy).ravel(),
        }
    )
    _heat = (
        alt.Chart(_surface)
        .mark_rect()
        .encode(
            x=alt.X("x:O", axis=None),
            y=alt.Y("y:O", axis=None, sort="descending"),
            color=alt.Color("f:Q", scale=alt.Scale(scheme="viridis")),
        )
        .properties(width=360, height=360, title="f(x, y) = x² + 5y²")
    )
    _vec = (
        alt.Chart(_arrows)
        .mark_rule(color="white", strokeWidth=2)
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-2, 2])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-2, 2])),
            x2="x2",
            y2="y2",
        )
        .properties(width=360, height=360, title="−∇f: steepest descent directions")
    )
    _heat | _vec
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. The chain rule is backprop
        If $L=\ell(g(f(x)))$, then $\dfrac{\partial L}{\partial x}=\dfrac{\partial \ell}{\partial g}\,\dfrac{\partial g}{\partial f}\,\dfrac{\partial f}{\partial x}$.
        For vectors each factor is a Jacobian, and the product is a matrix product. Backpropagation computes it
        right to left, starting from the scalar loss, so every step is a cheap vector-times-Jacobian.

        ## 3. Two gradients you'll use constantly
        **Linear layer with squared error.** $\hat y=Wx$, $L=\tfrac12\lVert\hat y-y\rVert^2$.
        Then $\partial L/\partial\hat y=\hat y-y$ and $\partial L/\partial W=(\hat y-y)\,x^\top$, an outer product:
        error times input.

        **Softmax plus cross-entropy.** $p=\mathrm{softmax}(z)$, $L=-\sum_i y_i\log p_i$ with one-hot $y$.
        Chaining the softmax Jacobian $\mathrm{diag}(p)-pp^\top$ with $\partial L/\partial p_i=-y_i/p_i$ collapses to

        $$\frac{\partial L}{\partial z}=p-y .$$

        Predicted minus true. That's why every classifier and every LLM uses this pair: the gradient is simple,
        bounded, and never vanishes while the prediction is wrong.

        Let's check both against finite differences.
        """
    )
    return


@app.cell
def _(mo, np):
    def numgrad(f, x, h=1e-6):
        g = np.zeros_like(x)
        it = np.nditer(x, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = x[i]
            x[i] = old + h
            fp = f(x)
            x[i] = old - h
            fm = f(x)
            x[i] = old
            g[i] = (fp - fm) / (2 * h)
        return g

    _rng = np.random.default_rng(0)
    _W, _x, _y = _rng.standard_normal((3, 4)), _rng.standard_normal(4), _rng.standard_normal(3)

    def _loss_W(W):
        return 0.5 * np.sum((W @ _x - _y) ** 2)

    _err1 = np.abs(np.outer(_W @ _x - _y, _x) - numgrad(_loss_W, _W.copy())).max()

    def _softmax(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    _z, _t = _rng.standard_normal(5), np.eye(5)[2]

    def _loss_z(z):
        return -np.sum(_t * np.log(_softmax(z)))

    _err2 = np.abs((_softmax(_z) - _t) - numgrad(_loss_z, _z.copy())).max()
    mo.md(
        f"Linear layer: max |(ŷ−y)xᵀ − numerical| = **{_err1:.1e}**  \n"
        f"Softmax + cross-entropy: max |(p−y) − numerical| = **{_err2:.1e}**"
    )
    return (numgrad,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4. Why some functions kill gradients
        The chain rule multiplies local derivatives. If many of them are small, the product vanishes.
        The sigmoid's derivative is at most $0.25$, so 10 sigmoid layers can shrink a gradient by $0.25^{10}\approx10^{-6}$.
        This is why modern networks use ReLU or GELU, residual connections and normalisation.
        """
    )
    return


@app.cell
def _(alt, np, pd):
    _x = np.linspace(-6, 6, 241)
    _s = 1 / (1 + np.exp(-_x))
    _df = pd.concat(
        [
            pd.DataFrame({"x": _x, "value": _s * (1 - _s), "function": "sigmoid'(x)"}),
            pd.DataFrame({"x": _x, "value": (_x > 0).astype(float), "function": "ReLU'(x)"}),
        ]
    )
    alt.Chart(_df, title="Local derivatives: sigmoid peaks at 0.25, ReLU passes 1").mark_line().encode(
        x="x:Q",
        y="value:Q",
        color="function:N",
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Check questions
        1. In $\partial L/\partial W=(\hat y-y)x^\top$, what happens to the update for $W$ when an input feature $x_j$ is always 0? What does that mean for unused features?
        2. Derive $\partial L/\partial z=p-y$ yourself from $J=\mathrm{diag}(p)-pp^\top$ and $\partial L/\partial p_i=-y_i/p_i$. Where does the $\sum_i y_i=1$ fact get used?
        3. Why does backprop go from the loss backwards rather than from the inputs forwards? Think about the shapes: the loss is one number, the parameters are millions.
        """
    )
    return


if __name__ == "__main__":
    app.run()
