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
        # Foundations, lesson 0: the Jacobian and entropy

        Two tools that lesson 1 used without introducing. Both connect to your EE background:
        the Jacobian is **small-signal linearisation** for vector functions, and entropy is
        **Shannon's entropy** from communications theory, measured in nats instead of bits.

        ## Part 1. The Jacobian

        For a scalar function $f(x)$, the derivative says how the output moves when you nudge the input.
        For a vector function $f:\mathbb{R}^n\to\mathbb{R}^m$ you need one number per (output, input) pair:

        $$J_{ij}=\frac{\partial f_i}{\partial x_j},\qquad f(x+\delta)\approx f(x)+J\,\delta .$$

        $J$ is the best linear approximation of $f$ near $x$: exactly the small-signal model of a
        nonlinear circuit around its operating point.

        **Chain rule = matrix product:** $J_{g\circ f}(x)=J_g(f(x))\,J_f(x)$. Backpropagation is this
        product evaluated right to left as vector-Jacobian products, so frameworks never build $J$ explicitly.

        **Small example:** $f(x_1,x_2)=(x_1^2,\;x_1x_2)$ gives
        $J=\begin{pmatrix}2x_1 & 0\\ x_2 & x_1\end{pmatrix}$.

        **Softmax:** $p_i=e^{z_i}/\sum_k e^{z_k}$. Differentiating,
        $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$, so $J=\mathrm{diag}(p)-pp^\top$.
        Read row $i$ as: "if I nudge each logit, how does probability $i$ move?" Raising $z_i$ raises $p_i$
        and takes probability from every other token, because the probabilities must still sum to 1.

        Below we check the formula against finite differences, the same check you'd do on a circuit simulator.
        """
    )
    return


@app.cell
def _(np):
    def softmax(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    def softmax_jacobian(z):
        p = softmax(z)
        return np.diag(p) - np.outer(p, p)

    def numerical_jacobian(f, z, h=1e-6):
        cols = []
        for j in range(len(z)):
            dz = np.zeros_like(z)
            dz[j] = h
            cols.append((f(z + dz) - f(z - dz)) / (2 * h))  # central difference
        return np.stack(cols, axis=1)

    return numerical_jacobian, softmax, softmax_jacobian


@app.cell
def _(mo, np, numerical_jacobian, softmax, softmax_jacobian):
    _z = np.array([2.0, 1.0, 0.5, 0.0, -1.0, -2.0])
    _err = np.abs(softmax_jacobian(_z) - numerical_jacobian(softmax, _z)).max()
    mo.md(f"Max |analytic − finite difference| over the 6×6 Jacobian: **{_err:.1e}** (the formula is right).")  # noqa: RUF001
    return


@app.cell
def _(mo):
    temperature = mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="logit scale (multiplies the logits)")
    temperature  # noqa: B018 (marimo displays the last expression)
    return (temperature,)


@app.cell
def _(np, pd, softmax, softmax_jacobian, temperature):
    _z = np.array([2.0, 1.0, 0.5, 0.0, -1.0, -2.0]) * temperature.value
    _J = softmax_jacobian(_z)
    tokens = [f"t{i}" for i in range(6)]
    jac_df = pd.DataFrame(
        [
            {"output p_i": tokens[i], "input z_j": tokens[j], "dp_i/dz_j": float(_J[i, j])}
            for i in range(6)
            for j in range(6)
        ]
    )
    prob_df = pd.DataFrame({"token": tokens, "p": softmax(_z)})
    return jac_df, prob_df, tokens


@app.cell
def _(alt, jac_df, prob_df, tokens):
    _probs = (
        alt.Chart(prob_df, title="Softmax probabilities")
        .mark_bar()
        .encode(
            x=alt.X("token:N", sort=tokens),
            y=alt.Y("p:Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=["token", alt.Tooltip("p:Q", format=".3f")],
        )
    )
    _heat = (
        alt.Chart(jac_df, title="Jacobian dp_i/dz_j")
        .mark_rect()
        .encode(
            x=alt.X("input z_j:N", sort=tokens),
            y=alt.Y("output p_i:N", sort=tokens),
            color=alt.Color("dp_i/dz_j:Q", scale=alt.Scale(scheme="redblue", domainMid=0, reverse=True)),
            tooltip=["output p_i", "input z_j", alt.Tooltip("dp_i/dz_j:Q", format=".3f")],
        )
    )
    _probs | _heat
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        Move the slider. At a small scale the probabilities are nearly uniform and the Jacobian is faint.
        At a large scale one token wins and the Jacobian fades again. That fading is exactly the vanishing
        gradient lesson 1 is about.

        ## Part 2. Entropy

        $$H(p)=-\sum_i p_i\log p_i$$

        This is the average surprise, $-\log p_i$, of an outcome drawn from $p$. With $\log_2$ it's in bits,
        as in Shannon's channel theory. With the natural log, as in ML code, it's in nats ($1$ bit $=\ln 2\approx0.693$ nats).

        - **Bounds:** $0\le H(p)\le\log n$. It is $0$ for a one-hot $p$ (no surprise) and $\log n$ for uniform $p$.
        - **Intuition for attention:** $e^{H}$ is the **effective number of tokens attended**.
          In lesson 1, scaled attention had $H\approx4.74$, so $e^{4.74}\approx114$ keys. Unscaled at $d_k=512$ had
          $H=0.23$, so $e^{0.23}\approx1.3$ keys: almost one-hot.
        - **Coming next:** language models are trained by minimising **cross-entropy**,
          $-\sum_i y_i\log p_i$, between the true next token $y$ and the predicted $p$. Same idea, two distributions.
        """  # noqa: E501
    )
    return


@app.cell
def _(np, pd):
    _q = np.linspace(1e-4, 1 - 1e-4, 200)
    binary_df = pd.DataFrame(
        {
            "P(heads)": _q,
            "entropy (bits)": -(_q * np.log2(_q) + (1 - _q) * np.log2(1 - _q)),
        }
    )
    return (binary_df,)


@app.cell
def _(alt, binary_df):
    alt.Chart(binary_df, title="Entropy of a biased coin: max 1 bit when fair").mark_line().encode(
        x="P(heads):Q",
        y="entropy (bits):Q",
    )
    return


@app.cell
def _(mo, np, softmax, temperature):
    _p = softmax(np.array([2.0, 1.0, 0.5, 0.0, -1.0, -2.0]) * temperature.value)
    _H = float(-(_p * np.log(_p)).sum())
    mo.md(
        f"At the slider's current scale, the 6-token softmax has entropy **{_H:.2f} nats** "
        f"(max {np.log(6):.2f}), i.e. about **{np.exp(_H):.1f}** effective tokens."
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Check questions
        1. For $f(x)=Ax+b$ with $A\in\mathbb{R}^{m\times n}$, what is the Jacobian, and why does that make the
           "small-signal" picture exact for linear layers?
        2. Using $J=\mathrm{diag}(p)-pp^\top$, show that each row of $J$ sums to zero. What does that tell you
           about adding the same constant to every logit?
        3. A head attends uniformly to 16 tokens. What is its entropy in nats and bits, and what is $e^{H}$?
        """
    )
    return


if __name__ == "__main__":
    app.run()
