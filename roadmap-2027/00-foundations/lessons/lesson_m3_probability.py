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
        # Math for ML, M3: probability

        **Self-test (skip the lesson if all three are easy):**
        1. $X$ and $Y$ are independent with variance 1. What is $\mathrm{Var}(X+Y)$? And $\mathrm{Var}(XY)$ if both also have mean 0?
        2. You flip a coin 10 times and see 7 heads. What value of $P(\text{heads})$ maximises the likelihood?
        3. An untrained language model spreads probability evenly over a 50,000-token vocabulary. What is its cross-entropy loss in nats?

        ## 1. Expectation and variance
        $\mathbb{E}[X]$ is the long-run average; $\mathrm{Var}(X)=\mathbb{E}[(X-\mathbb{E}X)^2]$ is the spread.
        Two rules do most of the work in ML:
        - $\mathbb{E}$ is linear: $\mathbb{E}[aX+bY]=a\,\mathbb{E}X+b\,\mathbb{E}Y$, always.
        - For **independent** variables, variances add: $\mathrm{Var}(\sum_i X_i)=\sum_i\mathrm{Var}(X_i)$.

        **The √d_k argument from lesson 1 is exactly this.** If $q_t,k_t$ are independent with mean 0 and variance 1,
        each product $q_tk_t$ has mean 0 and variance 1, so $q\cdot k=\sum_{t=1}^{d}q_tk_t$ has variance $d$ and
        standard deviation $\sqrt d$. Dividing by $\sqrt d$ brings it back to 1. Let's check by simulation.
        """
    )
    return


@app.cell
def _(np, pd):
    _rng = np.random.default_rng(0)
    _rows = []
    for _d in [16, 64, 256]:
        _q = _rng.standard_normal((20000, _d))
        _k = _rng.standard_normal((20000, _d))
        _dot = (_q * _k).sum(1)
        for _v in _dot[:1500]:
            _rows.append({"d": f"d = {_d}", "q·k": _v, "q·k / √d": _v / np.sqrt(_d)})
    dots_df = pd.DataFrame(_rows)
    dots_df.groupby("d")[["q·k", "q·k / √d"]].std().rename(columns=lambda c: f"std of {c}")
    return (dots_df,)


@app.cell
def _(alt, dots_df):
    _raw = (
        alt.Chart(dots_df, title="q·k spreads as √d")
        .mark_bar(opacity=0.6)
        .encode(
            x=alt.X("q·k:Q", bin=alt.Bin(maxbins=60)),
            y=alt.Y("count():Q", stack=None),
            color="d:N",
        )
        .properties(width=320, height=220)
    )
    _scaled = (
        alt.Chart(dots_df, title="q·k / √d has std 1 for every d")
        .mark_bar(opacity=0.6)
        .encode(
            x=alt.X("q·k / √d:Q", bin=alt.Bin(maxbins=40)),
            y=alt.Y("count():Q", stack=None),
            color="d:N",
        )
        .properties(width=320, height=220)
    )
    _raw | _scaled
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Maximum likelihood, and why it *is* cross-entropy
        Given data and a model with parameter $\theta$, the **likelihood** is $P(\text{data}\mid\theta)$.
        Maximum likelihood estimation (MLE) picks the $\theta$ that makes the observed data most probable.
        Products of probabilities underflow, so we maximise the **log**-likelihood instead (same maximiser).

        For a coin with $h$ heads in $n$ flips: $\log L(\theta)=h\log\theta+(n-h)\log(1-\theta)$, maximised at $\theta=h/n$.

        Now the key identity. For a classifier predicting $p_\theta(y\mid x)$, the average negative log-likelihood of the
        true labels is
        $$-\frac1N\sum_{n}\log p_\theta(y_n\mid x_n),$$
        which is exactly the **cross-entropy** between the one-hot labels and the predictions.
        So "train with cross-entropy loss" and "do maximum likelihood" are the same sentence.
        A language model is a classifier over the next token, trained this way on trillions of tokens.
        """
    )
    return


@app.cell
def _(mo):
    heads = mo.ui.slider(0, 20, step=1, value=7, label="heads out of 20 flips")
    heads
    return (heads,)


@app.cell
def _(alt, heads, np, pd):
    _th = np.linspace(0.01, 0.99, 197)
    _ll = heads.value * np.log(_th) + (20 - heads.value) * np.log(1 - _th)
    _df = pd.DataFrame({"θ = P(heads)": _th, "log-likelihood": _ll})
    _line = (
        alt.Chart(_df, title=f"Log-likelihood peaks at θ = {heads.value}/20 = {heads.value / 20:.2f}")
        .mark_line()
        .encode(
            x="θ = P(heads):Q",
            y=alt.Y("log-likelihood:Q", scale=alt.Scale(zero=False)),
        )
    )
    _rule = (
        alt.Chart(pd.DataFrame({"θ = P(heads)": [heads.value / 20]})).mark_rule(color="red").encode(x="θ = P(heads):Q")
    )
    _line + _rule
    return


@app.cell
def _(mo, np):
    _V = 50257  # GPT-2 vocabulary size
    mo.md(
        rf"""
        **A sanity check you'll use when training your GPT.** At initialisation a model is roughly uniform over the
        vocabulary, so its loss should be about $\ln V$. For GPT-2's $V={_V}$, that's **{np.log(_V):.2f} nats**.
        If your first logged loss is far above this, something is wrong with the initialisation; if it's far below,
        you're probably leaking the target into the input.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. The Gaussian, briefly
        $\mathcal{N}(\mu,\sigma^2)$ shows up for two reasons: sums of many independent pieces tend toward it
        (central limit theorem, which is why $q\cdot k$ looks Gaussian above), and minimising squared error is MLE
        under Gaussian noise. Weight initialisation draws from it with a carefully chosen $\sigma$ so activations keep
        unit variance layer after layer: the same variance argument as $\sqrt{d_k}$.

        ## Failure modes in practice
        - **Independence assumed, not true:** the $\sqrt d$ argument holds at initialisation. After training, $q$ and $k$ become correlated and the logit scale drifts, which is why extra normalisation is sometimes needed.
        - **log(0):** a model that assigns probability 0 to the true token has infinite loss. Always compute losses from logits (`log_softmax`), never `log(softmax(...))`.
        - **Leakage in splits:** probability statements assume test data is drawn independently of training data. Leave-one-subject-out in Block 2 exists because windows from the same person are not independent.

        ## Check questions
        1. Each of $d$ terms $q_tk_t$ has variance 1 only if $q_t$ and $k_t$ have variance 1. If instead each has variance $s^2$, what is $\mathrm{Var}(q\cdot k)$, and what should we divide by?
        2. Why does maximising the log-likelihood give the same $\theta$ as maximising the likelihood?
        3. Your GPT's first logged loss is 4.2 with a 50,257-token vocabulary. Is that good news? What would you check?
        """
    )
    return


if __name__ == "__main__":
    app.run()
