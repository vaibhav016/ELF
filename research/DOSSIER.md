# Post-training of Diffusion Language Models: landscape dossier

PRIVATE working notes (Vaibhav Singh). Not for publication or commit. Compiled 2026-06-04.
Citations tagged in `citations.md` as [confident] or [VERIFY]. Every arxiv ID used as a load-bearing
claim below was checked by direct fetch unless marked [VERIFY].

## TL;DR

Two sub-fields, very different maturity:

- **Discrete (masked) DLM post-training is crowded.** Since d1/diffu-GRPO (Apr 2025) ~15 papers all
  attack the *same* obstacle: a masked diffusion LM has no tractable sequence likelihood, so GRPO-style
  RL needs a surrogate log-prob, and every paper is a different bias/variance trade on that surrogate
  plus an ad-hoc fix for credit assignment. The estimator is the battleground.
- **Continuous / flow-matching LM post-training is essentially empty.** Continuous embedding-flow LMs
  (ELF, LangFlow, CoDAR) only just became competitive with discrete ones (2026), and *nobody has done
  RL / preference / reasoning post-training on them for text*. Yet the continuous probability-flow ODE
  gives a tractable likelihood (instantaneous change-of-variables) and smooth differentiable
  trajectories, which should make exactly the thing the discrete field is struggling with (log-prob for
  policy gradients, exact DPO, reward guidance) *easier*. Flow-GRPO proved the ODE->SDE RL machinery
  works, but only for images.

The hinge: **the discrete field is spending enormous effort approximating a quantity that is nearly
free in the continuous formulation, and the continuous field has not yet been pointed at reasoning.**

---

## Thread A: discrete (masked/absorbing) DLM reasoning + RL

### A.0 Foundations (the substrate everyone post-trains)
- **LLaDA** `2502.09992` [confident]: 8B masked diffusion LM from scratch, parity with LLaMA3-8B; the
  default base model for nearly every RL paper below. **Dream-7B** `2508.15487` [confident]: strong on
  planning (Countdown, Sudoku).
- **MDLM** `2406.07524`, **SEDD** `2310.16834`, **MD4** `2406.04329`: the masked-diffusion ELBO reduces
  to a time-weighted masked cross-entropy. **RADD** `2406.03736`: masked diffusion is equivalent to an
  any-order autoregressive model; `NLL_diffusion <= E_pi[NLL_ARM(pi)]`. This equivalence is the key
  structural fact (it is what makes "exact" any-order likelihood possible, and what motivates
  order-aware methods).

### A.1 The central problem: log-prob estimation for policy gradients
GRPO needs `log pi_theta(answer | prompt)`. For masked diffusion this is intractable. The literature is
a ladder of estimators, from cheap+biased to expensive+exact:
- **d1 / diffu-GRPO** `2504.12216` [confident] (Zhao, Gupta, Zheng, Grover): masked SFT + GRPO, with a
  **one-step-unmasking, per-token, mean-field** log-prob (assumes tokens independent given the prompt).
  Cheap, "severely biased" by their own admission. The paper everyone builds on.
- **wd1** `2507.08838` (Tang et al.): reformulate the RL objective as a **weighted log-likelihood**
  needing only *one* policy-likelihood approximation instead of GRPO's three (policy/old/ref). Ratio-free
  -> lower variance. Reports large gains over diffu-GRPO.
- **d2** `2509.21474` (Wang, Turok, Schiff, Arriola, Kuleshov), "Improving Reasoning in DLMs via
  Trajectory Likelihood Estimation": **d2-AnyOrder** gets *exact* trajectory likelihood in a single
  forward pass for any-order models; **d2-StepMerge** is a compute/accuracy-tunable approximation for
  standard masked models. This is the principled answer to d1's bias, exploiting the RADD equivalence.
- **GDPO** `2510.08554` (Rojas et al., Tao, Deng): keeps the ELBO but kills its variance with a
  **semi-deterministic Monte Carlo** estimator (deterministic integral on pivotal dimensions, MC on the
  rest); provably lower variance than double-MC.
- **SPG** `2510.09541` [VERIFY]: "sandwiched" upper+lower bounds on log-likelihood instead of a one-sided
  ELBO, to cut policy-gradient bias.
- **AGRPO** `2510.04019` (Anthony Zhan), "Simple Policy Gradients for Reasoning with DLMs": treats the
  multi-step denoising as an **MDP** and does MC policy gradients on individual denoising steps rather
  than whole sequences.
- **coupled-GRPO** in **DiffuCoder** `2506.20639` (Gong et al., Apple): **antithetic / complementary
  mask** sampling so the policy and reference log-probs share noise -> variance reduction. Code domain.

Takeaway: the field has converged on "the estimator is the bottleneck" and is iterating on
bias (d1 -> SPG/d2) and variance (GDPO, coupled-GRPO, wd1). No consensus winner; that itself is a signal.

### A.2 Credit assignment (over denoising steps x token positions)
Outcome rewards give one scalar at the end; which step and which position mattered is unknown.
- **DCoLT** `2505.10446` [confident] (NeurIPS 2025): trajectory-level outcome RL treating each denoising
  step as a latent "thought"; bidirectional, no CoT-format constraint.
- A 2025-2026 **wave** of step/position credit-assignment papers (tree-structured rollouts, denoising
  "progress scores", intermediate-state branching). Several specific IDs the research agents returned
  here are **post-cutoff and unverified** (see citations.md, [VERIFY]); treat the *trend* as real (it
  follows directly from DCoLT + d2) but do not cite specific IDs until checked.
- Status: still mostly heuristic. **No unified theory** of optimal credit-assignment granularity for the
  denoising MDP. This is gap G3.

### A.3 KL / regularization
KL(pi || pi_ref) needs the intractable density, so it is approximated by the same surrogates as A.1.
Reported failure modes specific to diffusion: entropy collapse and length/format gaming are said to be
*worse* than AR because parallel generation lets all positions inflate together. No principled, tight,
tractable KL surrogate exists. This is gap G4.

### A.4 Preference optimization
- **VRPO / LLaDA-1.5** `2505.19223` (Zhu et al., Chongxuan Li): DPO for masked diffusion with a formal
  bias+variance analysis of the ELBO-based preference loss; antithetic sampling + optimal MC budget.
  The careful preference-side analogue of GDPO.
- **Diffusion-DPO** `2311.12908` [confident] (Wallace et al.): the original; image diffusion; ranks pairs
  by **ELBO** as a log-prob proxy (biased ranking). The text/discrete adaptation is VRPO.

### A.5 Decoding and inference-time scaling
- **ReMDM** `2503.00307` [confident]: a remasking backward process so committed tokens can be
  un-masked and regenerated -> iterative refinement; more steps -> better quality (test-time compute).
- Reward-guided sampling / SMC / best-of-N for DLMs exist (e.g. particle-Gibbs style guidance, `2507.08390`
  [VERIFY]). Training-time RL and test-time scaling are studied **separately**; their interaction is open
  (part of gap G6).

### A.6 Other context
MMaDA `2505.15809` (multimodal diffusion), SDAR `2510.06303` (block diffusion x AR hybrid),
LLaDA2.0 (scaling, [VERIFY]). Not central to the gaps but show the ecosystem.

---

## Thread B: continuous / flow-matching language models + post-training

### B.1 Continuous embedding flows just became competitive (2026)
- **ELF: Embedded Language Flows** `2605.10938` [confident, fetched] (Hu, Qiu, Lu, Zhao, T. Li, Yoon Kim,
  Andreas, Kaiming He): flow matching in a continuous embedding space; **convert to discrete tokens only
  at the final step** via a shared-weight net (no per-step discretization loss). Claims it beats leading
  discrete+continuous DLMs with fewer sampling steps, and that **image-domain tricks like classifier-free
  guidance transfer straight to language** because you stay continuous.
- **LangFlow** `2604.11748` [confident, fetched] (Y. Chen, C. Liang, ..., Ge Liu): embedding-space
  diffusion as Bregman-divergence flow matching, with an **ODE-based NLL bound** for principled
  likelihood evaluation + learnable noise schedule + self-conditioning. PPL competitive with top discrete
  DLMs. The ODE-NLL bound is directly relevant to post-training (it is the tractable likelihood handle).
- **CoDAR** `2603.02547` [confident, fetched] (Shen, Zhao, He, Z. Lin): identifies **token rounding** as
  the bottleneck of continuous DLMs; fixes it with a context-conditional AR decoder that does learned,
  contextualized rounding from the denoised embeddings.
- Lineage: Diffusion-LM `2205.14217`, PLAID `2305.18619` (likelihood-based), SSD-LM `2210.17432` (simplex,
  semi-AR), DiffuSeq `2210.08933`, GENIE `2212.11685`, BFN `2308.07037`, TESS / TESS-2 `2305.08379` /
  `2502.13917` (logit/simplex, self-conditioned). [all confident]

### B.2 Simplex / discrete flow matching (the "no embedding, no rounding" route)
- **Dirichlet Flow Matching** `2402.05841` [confident] (Stark et al.): FM on the probability simplex via
  Dirichlet mixture paths; clean guidance; strong on DNA/protein (4D/20D simplices).
- **Discrete Flow Matching** (Gat et al., NeurIPS 2024) [confident]: general discrete FM with arbitrary
  source-target couplings. **Gumbel-Softmax FM** `2503.17361` [VERIFY] scales simplex FM a bit.
- The open scaling wall: these are demonstrated on small simplices (4-20 dims); **natural-language vocab
  is 30k-50k dims** and nobody has made simplex FM work there. (gap, but more engineering-flavored.)

### B.3 Post-training for continuous/flow generative models (the empty quadrant)
- **Flow-GRPO** `2505.05470` [confident, fetched] (J. Liu et al.): online GRPO for flow matching via an
  **ODE->SDE conversion** (deterministic sampler made stochastic, same marginals, so you can explore) +
  denoising reduction. Works very well, but **images only; never applied to text.**
- **FlowRL** `2509.15207` [confident, fetched] (Zhu et al.): "flow" here means *reward-distribution
  matching* (reverse-KL to a reward-tilted target, vs reward maximization) for **autoregressive** LLM
  reasoning. A conceptual analogue, not a diffusion method, but its distribution-matching framing is
  directly portable to continuous flow LMs.
- **CCDD** `2510.03206` [confident, fetched] (Cai Zhou et al., Tommi Jaakkola, Lester Mackey, Dinghuai
  Zhang; ICML 2026), "Make Your Diffusion LM a Latent Reasoner": joint diffusion over a **continuous
  representation space union a discrete token space**, one model denoising both -> latent reasoning with
  discrete expressivity. This is the closest existing thing to "reasoning in continuous space" and is the
  natural baseline/springboard for the continuous proposals.
- **Diffusion-DPO** `2311.12908`, **DDPO** `2305.13301` [confident]: RL/preference for *image* diffusion.
- Tractable-likelihood plumbing that nobody has wired into text RL: probability-flow ODE + instantaneous
  change-of-variables gives exact log-likelihood for continuous models (`2305.03935` MLE-for-diffusion-ODE
  [VERIFY]).

### B.4 Why discrete overtook continuous (so we attack the right thing)
Not expressiveness. The practical reasons: (1) **embedding collapse** when embeddings are learned and the
velocity-field regression degenerates; (2) **rounding** embeddings back to tokens loses information
(CoDAR's whole point); (3) likelihood/perplexity is awkward to evaluate (LangFlow's ODE-NLL bound is a
recent partial fix); (4) masked diffusion has a dead-simple cross-entropy objective. ELF/LangFlow/CoDAR
are now neutralizing 1-3. So the continuous route is freshly viable *right as* the discrete post-training
field is hitting the likelihood-estimation wall. That timing is the opportunity.

---

## The hinge observation (drives the proposals)

The discrete subfield's entire 2025-2026 output is, in effect, ways to approximate `log p` and assign
credit through a denoising process that has no closed-form density. The continuous flow formulation has
(a) a tractable likelihood via the PF-ODE, (b) smooth fully-differentiable generation trajectories, and
(c) an already-working RL machinery (Flow-GRPO's ODE->SDE) and guidance (CFG, per ELF). It has simply
never been pointed at language reasoning or preference optimization. The cross-cutting question
"does the continuous structure actually buy lower-variance/lower-bias post-training gradients than the
discrete estimators, and when?" is both the unifying theory and the thing that makes the continuous
proposals worth doing rather than assuming.
