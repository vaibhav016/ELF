# Research gaps: DLM post-training (distilled)

PRIVATE. Six gaps, each: the gap, why it is genuinely open, why it is *conceptual* (not an engineering
trick), and how to attack it at small scale (<=150M params, academic GPUs). Ordered by promise.
Concrete paper sketches that act on these are in `PROPOSALS.md`.

---

## G1. The continuous structure is unexploited for text post-training  [highest upside]
**Gap.** Continuous flow LMs (ELF `2605.10938`, LangFlow `2604.11748`) have a tractable PF-ODE likelihood
and smooth differentiable trajectories, but no one has used them for RL, preference optimization, or
reasoning *on text*. Flow-GRPO `2505.05470` built the ODE->SDE RL machinery but only for images.
**Why open.** The continuous LMs only reached parity in 2026; the RL community working on DLMs is
entirely on the discrete (LLaDA) side. The two literatures have not met.
**Why conceptual.** The contribution is *using the exact likelihood / ODE geometry as the estimator*,
replacing the biased ELBO surrogates the discrete field fights with. It is an estimator/structure claim,
not a tuning trick.
**Attack (small).** Take a ~100M ELF-style or CCDD model; implement Flow-GRPO ODE->SDE; use the PF-ODE
log-prob for GRPO advantages on verifiable rewards (GSM8K-small, Countdown, Sudoku); *measure gradient
variance* against discrete diffu-GRPO/AGRPO at matched scale. -> Proposal P1.

## G2. The bias of the mean-field log-prob in diffu-GRPO is unquantified
**Gap.** d1's one-step-unmasking log-prob assumes tokens are independent given the prompt. Everyone knows
it is biased; the fixes (d2 `2509.21474`, GDPO `2510.08554`, SPG, wd1) are empirical. There is no theory
saying *how* biased, as a function of what.
**Why open.** Hard to measure: you need a setting where the true sequence log-prob is computable to
compare against. Real LMs do not give you that.
**Why conceptual.** A bias bound in terms of inter-token mutual information and the masking ratio, plus a
provably-lower-bias corrected estimator, is a theory result. It would also *explain* why d2/GDPO/SPG help.
**Attack (small).** Use synthetic structured languages (HMMs, PCFGs) where the exact joint and exact
masked conditionals are computable; measure the diffu-GRPO estimator's bias vs the truth as you vary
correlation strength and mask ratio; derive the scaling; propose a stratified/antithetic correction and
test it on the synthetic ground truth, then on GSM8K-small. -> Proposal P3.

## G3. No unified credit-assignment theory for the denoising MDP
**Gap.** Credit over (denoising step) x (token position) is handled by heuristics (trajectory rewards,
tree branching, "progress scores"). No principled account of the right granularity or the right
advantage decomposition for a diffusion trajectory.
**Why open.** The denoising MDP has an unusual structure (parallel emissions, any-order, reversible
remasking) that standard RL credit-assignment theory (TD(lambda), n-step returns) was not written for.
**Why conceptual.** Adapting value-decomposition / advantage theory to the denoising MDP, with a claim
about optimal granularity, is theory. The heuristics are the engineering; the theory is the gap.
**Attack (small).** Formalize the denoising-MDP; derive a step/position advantage decomposition; test on
tasks with a *known* step structure (Sudoku: each cell-fill is a clean sub-decision; Countdown) where you
can check whether the theory's credit matches the true sub-task contribution. Feeds P4 and the cross-cut.

## G4. KL-to-reference has no tight tractable surrogate in discrete DLM RL
**Gap.** KL(pi||pi_ref) needs the intractable density; it is approximated with the same biased ELBO,
which is reported to under-regularize (entropy collapse, length/format gaming worse than AR).
**Why open.** Same intractability as G2, but for a divergence rather than a point log-prob; the variance
compounds.
**Why conceptual.** A tractable KL surrogate with a tightness guarantee (or a sample-based KL that does
not need the density, e.g. via the RADD any-order equivalence) is a methods contribution.
**Attack (small).** Reuse the synthetic-language testbed from G2 to measure surrogate-KL error; try a
RADD-permutation-based KL estimator; check whether tighter KL fixes entropy collapse on GSM8K-small.
(Strong as a *section* inside P3 rather than its own paper.)

## G5. Any-order generation is the unique DLM advantage and RL ignores it
**Gap.** Masked DLMs can emit tokens in any order (RADD), but RL post-training uses fixed or confidence-
based decoding order and never *optimizes* the order. For planning (Sudoku, Countdown, proofs) the order
is most of the problem.
**Why open.** Order has been studied for *sampling quality*, not as an RL-optimized policy with its own
reward signal. d1/d2/etc. all hold order fixed.
**Why conceptual.** Making generation order a learned policy jointly optimized with content, and showing
it is the lever that gives DLMs an edge over AR on planning, is a new problem formulation, not a trick.
**Attack (small).** Add a position-selection policy head; jointly RL (which position, which token) with a
verifiable reward; compare learned order vs confidence/left-to-right on planning tasks at <=150M.
-> Proposal P4.

## G6. No principled continuous-vs-discrete comparison of post-training gradients
**Gap.** It is *assumed* the continuous route gives cleaner gradients (G1) and *assumed* the discrete
estimators are the bottleneck (G2), but nobody has measured continuous-ODE vs discrete-ELBO policy-
gradient bias/variance head-to-head under matched conditions, or characterized when each wins.
**Why open.** Requires building both pipelines and a controlled comparison; each community only builds its
own side.
**Why conceptual.** The deliverable is a characterization (a regime map: sequence length, token
correlation, reward sparsity -> which estimator dominates), which is exactly the theory the field lacks.
**Attack (small).** The variance instrumentation from P1 (continuous) and P3 (discrete) on the *same*
synthetic tasks and GSM8K-small, with one controlled axis at a time. -> the cross-cutting analysis that
ties P1 and P3 together; can stand alone as a short empirical-theory paper.

---

### What to avoid (out of scope by the user's rule: no engineering tricks)
Bigger models / more data / better infra; new sampler schedules tuned per-benchmark; reward-model
engineering; multimodal extensions for reach; pure systems speedups. These show up across the surveyed
papers but are not what we are after. Every gap above turns on a *conceptual claim* (estimator bias/
variance, credit-assignment theory, KL tractability, generation-order as policy, or continuous-ODE
structure), which is the filter for whether an idea belongs here.
