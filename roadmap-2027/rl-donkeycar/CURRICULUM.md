# RL from scratch to drive the Donkey Car: curriculum

Prof Luders, 2026-12-13. Draft for Alt.

## 0. Honest calibration first

On 2026-12-04 you could not yet answer the prerequisite self-tests (dot products, Jacobians, entropy, backprop). This project needs all of those, plus expectations, log-likelihoods and Gaussians. So the plan below starts with tabular RL, which needs no neural networks, and runs it **alongside** Math M1 to M4 and micrograd. The deep phases (DQN onwards) open only after micrograd is done. That is a sequencing rule, not a judgement: RL bugs are silent, and if the math underneath is shaky you will not be able to tell a bug from bad luck.

Second honest point: this competes with Block 0 of Roadmap 2027 for your 7 hours. See the decision at the end.

## 1. Which algorithm, and why: SAC

**Recommendation: implement Soft Actor-Critic (SAC) from scratch, on a VAE latent of the camera image.**

Why SAC over the alternatives, for *your* constraints (real-time sim, continuous 2D action, physical car later):

| Option | Sample efficiency | Fit to Donkey | Verdict |
|---|---|---|---|
| REINFORCE / A2C / PPO | On-policy: every sample is used once or a few times, then thrown away. Typically needs 10^5 to 10^6+ steps. | At real-time stepping, 10^6 steps is many hours of sim per run, and you will need dozens of runs while debugging. | Implement REINFORCE as a lesson (it teaches the policy gradient). Do not make PPO the driving algorithm. |
| DQN on discretised steering | Off-policy with replay, so efficient. | Discrete steering gives jerky control; throttle must also be discretised; the action grid grows multiplicatively. | Implement on CartPole as a lesson (replay buffer + target network are reused in SAC). |
| DDPG / TD3 | Off-policy, continuous. | Works, but brittle hyperparameters, deterministic policy needs hand-made exploration noise. | Read TD3 for its clipped double-Q trick, which SAC uses. |
| **SAC** | Off-policy, continuous, replay. | Stochastic policy explores by itself, entropy temperature tunes itself, robust to hyperparameters. | **Build this.** |

Established evidence that this exact setup works: Antonin Raffin and Sokolkov (2019) trained SAC on a pre-trained VAE latent in this same Donkey simulator and report lane keeping after roughly 5,000 steps (minutes of driving). Kendall et al. (2018) did deep RL on a real car with a VAE state representation. This is a well-trodden path, which is what you want for a first from-scratch build: when it fails, the bug is yours, not the idea.

The key idea to internalise: **decouple representation from control.** Learning to see (VAE, trained once, offline, on images) is a supervised problem with dense gradients. Learning to act (SAC, on a 32-dim latent) is then a small-state continuous-control problem like Pendulum. End-to-end pixels-to-actions SAC is possible (SAC-AE, DrQ) but needs far more samples and is harder to debug. Make it a stretch goal.

## 2. Phases with deliverables

Hours are estimates at your pace. Each phase is one marimo notebook (or a small `src/` module plus a notebook for plots), Altair charts, in the laboratory repo.

### Phase 0. Prerequisites (already in Block 0)
Math M1 to M4, micrograd, a PyTorch training loop you wrote yourself. Specifically needed later: chain rule through a composition, expectation as a weighted average, the Gaussian log-density, entropy of a Gaussian, Monte Carlo estimates and their variance.
**Gate:** you can derive `d/dθ log N(a; μ_θ, σ²)` by hand and train an MLP regressor in PyTorch without copying.

### Phase 1. Tabular RL foundations (about 10 h, can start now, no NN)
- Read: Sutton & Barto 2nd ed. (2018), ch. 3 (MDPs, returns, value functions, Bellman equations), ch. 4 (policy and value iteration), ch. 6 (TD, SARSA, Q-learning). Skim ch. 5 (Monte Carlo). Optional video: David Silver's UCL RL course (2015), lectures 1 to 5.
- Build: value iteration on a 4x4 gridworld (Altair heatmap of V and arrows of π); tabular Q-learning and SARSA on Gymnasium `CliffWalking-v1`, plotting why SARSA takes the safe path and Q-learning the cliff edge.
- Deliverable: notebook where Q-learning's greedy policy matches value iteration's optimal policy on the gridworld.
- Exercise: by hand, one Bellman backup on a 2-state MDP. Then: what happens to value iteration's convergence speed as γ goes 0.9 to 0.99, and why (contraction factor γ)?

### Phase 2. Function approximation and DQN (about 10 h, after micrograd)
- Read: S&B ch. 9 (skim, 9.1 to 9.4) and 11.3 (the "deadly triad": function approximation + bootstrapping + off-policy). Mnih et al. (2015) DQN, Nature: focus on experience replay and target network and why each is there.
- Build: DQN on `CartPole-v1` from scratch: replay buffer, target network, epsilon-greedy, Huber loss. First pass it through the probe environments (section 4).
- Deliverable: CartPole reaches 500 return on at least 3 of 5 seeds; ablation plot with and without target network.
- Why this phase matters for SAC: the replay buffer, the target network with Polyak averaging and the TD target are reused almost unchanged.

### Phase 3. Policy gradients (about 8 h)
- Read: Spinning Up (Achiam, 2018) Part 1 and Part 3 "Intro to Policy Optimization", S&B ch. 13 (13.1 to 13.5).
- Build: REINFORCE with a learned baseline on CartPole. Derive the log-derivative trick on paper first.
- Deliverable: plot of gradient variance with vs without baseline (same seeds). That single plot explains why actor-critic exists.
- Read-only: PPO (Schulman et al., 2017) so you know what you are *not* choosing and why (on-policy, sample hungry).

### Phase 4. SAC on low-dimensional state (about 12 h): the core build
- Read: Haarnoja et al. (2018), "Soft Actor-Critic Algorithms and Applications", arXiv 1812.05905 (the version with automatic temperature). Focus on sections 4 and 5. Fujimoto et al. (2018), TD3, ICML: only the clipped double-Q section. Spinning Up's SAC page as a compact pseudocode reference.
- The math you must own (derive each line):
  - Soft Q target: `y = r + γ(1−d) [ min_j Q̄_j(s',ã') − α log π(ã'|s') ]`, with `ã' ~ π(·|s')`.
  - Policy loss with the reparameterisation trick: `L_π = E[ α log π(ã|s) − min_j Q_j(s,ã) ]`, `ã = tanh(μ + σ·ε)`.
  - Tanh squashing correction: `log π(a|s) = log N(u; μ, σ) − Σ_i log(1 − tanh(u_i)²)`. Forgetting this is the single most common SAC bug.
  - Temperature loss: `L_α = −α · E[ log π(ã|s) + H_target ]`, with `H_target = −dim(A) = −2` for the car.
- Build: SAC on `Pendulum-v1`, then `LunarLanderContinuous-v3` (needs box2d) as a second check.
- Deliverable: your learning curves overlaid on CleanRL's `sac_continuous_action.py` and SB3 SAC, same env, 5 seeds each, mean and spread. "Done" means your curve sits inside their seed spread.
- Single-file reference to read *after* your first attempt, not before: CleanRL (Huang et al., 2022, JMLR).

### Phase 5. Vision: VAE encoder (about 12 h)
- Read: Kingma & Welling (2013), "Auto-Encoding Variational Bayes" (sections 2 and 3, the reparameterisation trick: same trick as the SAC actor). Raffin's "Learning to Drive Smoothly in Minutes" project page and repo for the Donkey-specific design.
- Build:
  1. Collect 10k to 20k frames from the Donkey sim by driving (keyboard/gamepad or a slow random policy) on `donkey-generated-roads-v0`. Save to disk.
  2. Preprocess: crop the sky and car hood (a region of interest), resize, normalise to [0,1]. Frame stacking is the textbook way to recover velocity; with a VAE the cheaper equivalent is to append the last few actions (command history) and speed to the latent.
  3. Train a convolutional VAE, latent size around 32. Watch reconstructions and a latent traversal (vary one dimension, decode).
- Deliverable: reconstruction grid plus a check that a tiny linear probe on the latent predicts `cte` from `info` well. If it can't, the latent does not contain what driving needs, and SAC will fail no matter what.
- Stretch (later): end-to-end CNN encoder trained by the critic with augmentation, DrQ (Kostrikov et al., ICLR 2021) or SAC-AE (Yarats et al., AAAI 2021).
- GPU note: a 32-dim latent VAE at around 80x160 input trains comfortably on your RTX 2060 in fp16/fp32. SAC networks on a 32-dim input are tiny; the GPU is not the bottleneck, the simulator is.

### Phase 6. SAC drives the Donkey (about 15 h)
Environment wrapper (your code, between env and agent):
- **Observation:** VAE latent (frozen encoder) + last N actions + speed.
- **Action:** SAC outputs in [−1,1]²; map steering to [−1,1] and throttle into a narrow band first (slow is easier), widen later.
- **Smoothness:** clip the steering change per step (Raffin's repo uses a max steering difference). This shrinks the action space the agent must explore and gives smooth driving.
- **Reward:** the env's cte reward works for lane keeping. A common shaping: a constant alive bonus plus a small throttle/speed term, and a crash penalty scaled by speed, so "crash fast" is worse than "crash slow". Change one term at a time and keep the env's raw reward logged separately so runs remain comparable.
- **Termination:** keep `|cte| > max_cte` and collision. Distinguish termination from time-limit truncation in the TD target (`d=1` only on true termination). Getting this wrong biases Q.
- **Training schedule:** the sim runs in real time, so gradient steps taken between env steps change the control frequency and add latency. Raffin's approach is to collect an episode, then do the gradient updates while the car is stopped. Do the same.
- **Sample budget:** measure steps/s first (exercise). Wall time = steps / (steps/s). Expect first lane keeping in the order of 5k to 20k steps based on Raffin's report; budget 50k for a robust lap. That is minutes to an hour per run, not days, which is why SAC + VAE.
- Deliverable: completes a lap of generated roads; video; your SAC vs SB3 SAC on the *same wrapper and VAE*, 3 seeds each. Then try a second track zero-shot and fine-tuned.

### Phase 7. Optional: the real car
- Retrain (or fine-tune) the VAE on real camera frames from your track. The sim-to-real gap is mostly visual, and the VAE is where you absorb it.
- Two routes: (a) train in sim, transfer the policy, fine-tune on the car; (b) train SAC on the car directly, as Kendall et al. (2018) did, with a human or a cte-proxy ending episodes. With ~5k steps needed, (b) is realistic and very instructive.
- Engineering: export encoder and actor to ONNX/TorchScript; measure end-to-end latency camera to motor; use the deterministic action `tanh(μ)` at test time; hard throttle cap and a kill switch.

## 3. Readings, verified

Core, in this order:
1. Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. Free PDF on the authors' site (incompleteideas.net). Ch. 3, 4, 6, then 9, 11.3, 13.
2. Achiam, *Spinning Up in Deep RL*, OpenAI, 2018. https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html (Part 3). Best bridge from S&B notation to deep RL code.
3. Mnih et al., "Human-level control through deep reinforcement learning", Nature 518, 2015. Replay and target network.
4. Fujimoto, van Hoof, Meger, "Addressing Function Approximation Error in Actor-Critic Methods" (TD3), ICML 2018, arXiv 1802.09477. Clipped double Q only.
5. Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", arXiv 1812.05905, 2018. The algorithm you build.
6. Raffin & Sokolkov, "Learning to Drive Smoothly in Minutes", 2019. https://araffin.github.io/project/learning-to-drive and repo github.com/araffin/learning-to-drive-in-5-minutes. Your blueprint for Phase 5 and 6.
7. Kendall et al., "Learning to Drive in a Day", arXiv 1807.00412, 2018. Phase 7 motivation.

Validation and engineering:
8. Andy Jones, "Debugging RL, Without the Agonizing Pain", https://andyljones.com/posts/rl-debugging.html. Probe environments. Read before Phase 2.
9. Henderson et al., "Deep Reinforcement Learning that Matters", AAAI 2018, arXiv 1709.06560. Why you need multiple seeds and why one good curve proves nothing.
10. Huang et al., "CleanRL", JMLR 23, 2022. Reference implementations to diff against.

Stretch:
11. Yarats et al., "Improving Sample Efficiency in Model-Free RL from Images" (SAC-AE), AAAI 2021, arXiv 1910.01741.
12. Kostrikov, Yarats, Fergus, "Image Augmentation Is All You Need" (DrQ), ICLR 2021, arXiv 2004.13649.

Lectures (optional, pick one): David Silver, UCL RL course 2015 (classic, follows S&B); Sergey Levine, Berkeley CS 285 (deeper, deep-RL focused; https://rail.eecs.berkeley.edu/deeprlcourse/).

## 4. How to validate your implementation

1. **Probe environments first** (Jones): one-step env with constant reward (tests value loss), reward depends on observation (tests value net input), reward depends on action (tests policy), two-step env (tests discounting/bootstrapping). Each should solve in seconds. A failure localises the bug.
2. **Log every run:** episode return and length; Q estimates vs actual discounted Monte Carlo returns from the same states (overestimation shows up here first); critic loss; policy entropy and α; policy σ; action histograms (steering saturating at ±1 means tanh saturation or reward problems); gradient norms; steps/s.
3. **Unit checks:** tanh log-prob correction against a numerical estimate; target network actually lagging (Polyak τ); `d` uses termination not truncation; replay buffer returns correctly aligned (s, a, r, s', d).
4. **Baselines:** same env, same wrapper, ≥3 to 5 seeds: CleanRL, then SB3 SAC. Compare curves with spread, not single runs.
5. **Donkey-specific:** linear probe of latent to cte before any RL; a hand-coded P-controller on cte (from `info`) as a sanity ceiling for what the wrapper allows.

## 5. Check questions (answer before Phase 2)

1. Q-learning is off-policy and SARSA on-policy. In one sentence each, what does the TD target sample from, and why does that make the replay buffer legal for one and not the other?
2. Why is the tanh correction term `−Σ log(1 − tanh(u)²)` needed, and what happens to α's automatic tuning if you omit it?
3. Your Donkey run's return goes up, then collapses after 15k steps while Q estimates keep rising. Name two likely causes and the log you would look at to tell them apart.

## 6. Time and the decision you need to make

Total roughly 70 to 80 hours: about 10 to 12 weeks at 7 h/week if it had the whole budget. Phase 1 overlaps usefully with Math M1 to M4 (it is probability and linear algebra in action), so it can run now.
