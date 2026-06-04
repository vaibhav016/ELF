# Paper proposals: DLM post-training

PRIVATE. Four concrete, small-scale (<=150M params), conceptual proposals: two continuous, two discrete,
plus a cross-cutting analysis that unifies them. Each has problem, hypothesis, method, minimal
experiments (model / data / baseline / the metric that actually tests the hypothesis), and the feasibility
note. None reduces to an engineering trick: each turns on a stated claim about likelihood, estimator
bias/variance, credit assignment, generation order, or continuous-ODE structure.

Shared cheap testbeds used below:
- **Synthetic structured languages** (HMM, PCFG): exact joint + exact masked conditionals computable, so
  estimator bias/variance can be measured against ground truth. The backbone of the theory claims.
- **Verifiable-reward reasoning**: GSM8K (small subset), Countdown, Sudoku. Cheap, automatically checkable,
  and Countdown/Sudoku are *planning* tasks where any-order/latent structure should matter.
- **Models**: a ~100-150M masked DLM (LLaDA-small / MDLM-style) and a ~100M continuous flow LM
  (ELF-style, or CCDD `2510.03206` as a ready continuous-latent base). Both trainable on a few academic GPUs.

---

## P1 (continuous, flagship). Flow-matching policy optimization for language reasoning
Acts on G1. Working title: "FlowGRPO-Text: exact-likelihood policy gradients for reasoning with continuous
language flows."

**Problem.** Discrete diffu-GRPO `2504.12216` spends its whole design budget approximating an intractable
sequence log-prob (one-step/mean-field, biased; d2/GDPO/SPG patch it). A continuous flow LM has an *exact*
log-likelihood along the probability-flow ODE (instantaneous change-of-variables) and a smooth
differentiable trajectory. Flow-GRPO `2505.05470` showed ODE->SDE online GRPO works, but only for images.
No one has done RL on a continuous *language* flow.

**Hypothesis.** GRPO on a continuous flow LM, using the PF-ODE log-prob for the policy ratio, yields
**lower-variance gradients and more stable reasoning RL** than discrete diffu-GRPO/AGRPO at matched model
size and compute, *because* the log-prob is exact rather than a biased ELBO surrogate.

**Method.** (1) Base = ~100M ELF-style continuous flow LM (or CCDD's continuous channel). (2) ODE->SDE
conversion (Flow-GRPO) to inject exploration noise while preserving marginals. (3) Compute per-rollout
`log pi(answer|prompt)` via the PF-ODE likelihood (or the LangFlow ODE-NLL bound `2604.11748` if exact is
too costly); form GRPO group-relative advantages on verifiable rewards. (4) KL to the SFT reference is
*exact* here, removing the discrete field's KL-surrogate problem (touches G4).

**Experiments.** GSM8K-small, Countdown, Sudoku. Baselines: diffu-GRPO and AGRPO `2510.04019` on a
size-matched LLaDA-small. **Primary metric: measured policy-gradient variance** (not just task accuracy) at
matched reward; secondary: sample efficiency (reward vs RL steps), final accuracy. The variance plot is the
paper's spine.

**Feasibility / risk.** ~100M models, short reasoning (<=512 tok), single-node. Risk: exact PF-ODE
likelihood may be expensive -> fall back to the ODE-NLL bound and report bound tightness. Risk: continuous
base may be weaker pre-RL -> the claim is about *RL gradient quality*, so match pre-RL quality or report
relative gains.

---

## P2 (continuous). ODE-DPO: exact-likelihood preference optimization for flow language models
Acts on G1 (preference side). Working title: "ODE-DPO: exact preferences for continuous language flows."

**Problem.** Diffusion-DPO `2311.12908` and the masked-diffusion VRPO `2505.19223` rank preference pairs by
an **ELBO** proxy for log-prob, which is a one-sided bound -> the ranking itself is biased, and VRPO needs a
whole variance-reduction apparatus to manage it. A continuous flow LM gives exact `log p` via the PF-ODE, so
the DPO log-ratio can be computed *exactly*.

**Hypothesis.** Exact-likelihood DPO on a flow LM produces **better-calibrated preference rankings and
stronger alignment per unit data** than ELBO-DPO (VRPO/Diffusion-DPO-style) at matched scale, and needs no
antithetic/variance machinery.

**Method.** Standard DPO loss but with `log pi(y|x)` from the PF-ODE (exact) for both winner and loser; KL
anchor exact. Compare against (a) ELBO-DPO on the same continuous model (ablate exact vs bound), and (b)
VRPO on a size-matched masked DLM. Diagnostic: on held-out pairs, correlate each method's implied log-prob
ordering with ground-truth preference (rank correlation) - directly tests "is the ranking less biased."

**Experiments.** A small preference set (e.g. a reasoning-correctness or instruction-following pref set,
or self-generated pairs scored by a verifier). Metrics: rank-correlation of log-prob vs preference; win-rate
vs reference; data efficiency. **Alt framing if a clean pref set is hard:** cast CoT as a *latent flow
trajectory*, decode only the final answer, and DPO/guide the latent path - leans on CCDD `2510.03206`.

**Feasibility / risk.** Same base as P1; preference data is the main cost -> use verifier-scored self-play
pairs. Risk: exact-vs-bound gap may be small -> then the finding ("bound is good enough") is itself useful
and still a clean paper.

---

## P3 (discrete, theory). How biased is the diffu-GRPO log-prob? A bias/variance theory + corrected estimator
Acts on G2 (+ G4). Working title: "Quantifying the mean-field bias of policy-gradient estimators for masked
diffusion LMs."

**Problem.** d1's per-token, one-step-unmasking log-prob assumes conditional independence of masked tokens.
It is universally called "biased," and d2/GDPO/SPG/wd1 are empirical responses, but there is **no theory of
how the bias scales** and therefore no principled corrected estimator.

**Hypothesis.** The estimator's bias scales with the **inter-token mutual information** captured by the
masking schedule and the **mask ratio**; a **stratified / antithetic** estimator (predict disjoint token
strata each with full context; share noise across policy/ref) provably reduces it at near-zero extra cost.

**Method.** (1) On synthetic HMM/PCFG languages with computable exact masked conditionals, measure the d1
estimator's bias and variance vs ground truth as functions of correlation strength and mask ratio; fit/derive
the scaling law. (2) Prove a bias bound in those terms. (3) Derive the stratified/antithetic corrected
estimator and prove lower bias; this also yields a tighter, sample-based KL surrogate (G4). (4) Validate:
synthetic ground truth first, then GSM8K-small RL with d1 vs corrected estimator (drop-in).

**Experiments.** Synthetic suite (exact-bias curves - the core figures); then LLaDA-small RL on GSM8K-small/
Countdown. Baselines: d1/diffu-GRPO, and (if reproducible) GDPO/wd1 as variance/ratio-free comparisons.
Metric: estimator bias/variance vs ground truth; then RL stability + final accuracy with the corrected drop-in.

**Feasibility / risk.** Mostly analysis + tiny models; the synthetic testbed is the asset and is cheap. Risk:
real-LM bias may be dominated by other factors -> the synthetic result still stands as the first exact
characterization, and the corrected estimator is a clean drop-in regardless.

---

## P4 (discrete). Order-aware RL for masked diffusion LMs
Acts on G5 (+ G3). Working title: "Learning to decide *what* and *when*: generation-order policies for
reasoning in masked DLMs."

**Problem.** Masked DLMs can emit tokens in any order (RADD `2406.03736` equivalence), which should be their
edge over AR on planning. But every RL method (d1, d2, AGRPO, ...) fixes the order (left-to-right or
confidence) and optimizes only content. Order is left on the table.

**Hypothesis.** Making generation **order** a learned policy, jointly RL-optimized with content under a
verifiable reward, beats fixed/confidence decoding on planning/reasoning - and the gap over AR *grows* with
how much the task rewards non-left-to-right reasoning (Sudoku > Countdown > GSM8K).

**Method.** Add a position-selection policy (a head scoring which masked position to fill next) alongside the
token policy; treat the pair (position, token) as the action in the denoising MDP; GRPO on verifiable reward.
This also forces a stance on step/position credit assignment (G3): use a simple position-attributed advantage
and compare to flat trajectory reward. Compare learned order vs left-to-right vs confidence-based remasking
(ReMDM `2503.00307`-style) on the same base.

**Experiments.** Sudoku, Countdown, GSM8K-small at <=150M. Metrics: task accuracy; **order-vs-task analysis**
(does the learned order correlate with task structure, e.g. constraint-propagation order in Sudoku?); gap to
an AR baseline as a function of task "order sensitivity." The order-structure analysis is the conceptual payoff.

**Feasibility / risk.** Small models; planning tasks are cheap and automatically checkable. Risk: joint
(order, token) RL may be unstable -> stage it (pretrain order head via imitation of an oracle order on
solvable instances, then RL).

---

## Cross-cutting. Continuous vs discrete post-training: a controlled gradient-quality study
Acts on G6; unifies P1 and P3. Could be a section spanning the proposals or a short stand-alone empirical-
theory paper.

**Question.** When does the continuous-ODE estimator (P1) actually beat the discrete-ELBO estimators (P3),
and when not? Characterize as a function of sequence length, inter-token correlation, and reward sparsity.

**Method.** Run both instrumented pipelines on the *same* synthetic tasks (where bias is measurable) and
GSM8K-small, sweeping one axis at a time, reporting gradient bias/variance and sample efficiency. Output a
**regime map** rather than a single "X wins" claim.

**Why it matters.** It converts the dossier's central assumption ("continuous structure should help") into a
measured, falsifiable characterization, and tells future work which route to take for which problem.

---

## Prioritization (suggested order to execute)
1. **P3** first: cheapest (mostly the synthetic testbed + analysis), de-risks the bias claims, and builds the
   instrumentation reused everywhere.
2. **P1**: the flagship; reuses P3's variance instrumentation on the continuous side.
3. **Cross-cutting** falls out of P1+P3 almost for free once both pipelines exist.
4. **P4** in parallel (independent, discrete-only, planning-focused) and **P2** once a continuous base + a
   preference/verifier set are in hand.
