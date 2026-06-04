# Citations (tagged by confidence)

PRIVATE. Knowledge cutoff Jan 2026; compiled 2026-06-04. Tags:
- **[fetched]** = abstract pulled this session, title/authors/claim confirmed.
- **[confident]** = well-established pre-/early-2025 paper, high confidence without re-fetch.
- **[VERIFY]** = returned by research agents but NOT confirmed; many are post-cutoff (2026) and some IDs
  or author lists may be hallucinated. **Do not cite in any paper until fetched and confirmed.**

## Verified this session [fetched]
- `2605.10938` ELF: Embedded Language Flows (Hu, Qiu, Lu, Zhao, T. Li, Yoon Kim, Andreas, Kaiming He, May 2026). Continuous embedding flow matching; discretize only at the final step; CFG transfers to language.
- `2505.05470` Flow-GRPO: Training Flow Matching Models via Online RL (J. Liu et al.). ODE->SDE online GRPO; **images only.**
- `2604.11748` LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling (Y. Chen, C. Liang, ..., Ge Liu, Apr 2026). Bregman-divergence flow matching + ODE-based NLL bound.
- `2603.02547` CoDAR: Continuous Diffusion LMs Are More Powerful Than You Think (Shen, Zhao, He, Z. Lin, Mar 2026). Context-conditional AR decoder for learned rounding.
- `2510.04019` Simple Policy Gradients for Reasoning with Diffusion LMs / AGRPO (Anthony Zhan). Denoising-as-MDP, step-wise MC policy gradient. [note: single author; agent mis-attributed earlier]
- `2509.21474` d2: Improving Reasoning in DLMs via Trajectory Likelihood Estimation (G. Wang, Turok, Schiff, Arriola, Kuleshov). d2-AnyOrder (exact, 1 pass), d2-StepMerge (approx).
- `2510.08554` GDPO: Group Diffusion Policy Optimization (Rojas, ..., Tao, Deng). Semi-deterministic MC variance reduction of the ELBO estimator.
- `2509.15207` FlowRL: Matching Reward Distributions for LLM Reasoning (Zhu et al.). Reverse-KL distribution matching; **autoregressive LLMs**, not diffusion (conceptual analogue).
- `2510.03206` CCDD: Coevolutionary Continuous Discrete Diffusion - Make Your DLM a Latent Reasoner (Cai Zhou, ..., Jaakkola, Mackey, D. Zhang; ICML 2026). Joint continuous+discrete diffusion; latent reasoning.
- `2507.08838` wd1: Weighted Policy Optimization for Reasoning in DLMs (Tang, Dolga, Yoon, Bogunovic). Ratio-free, single-likelihood-approximation.
- `2505.19223` LLaDA 1.5 / VRPO: Variance-Reduced Preference Optimization (Zhu, ..., Chongxuan Li). DPO for masked diffusion + formal bias/variance analysis.
- `2506.20639` DiffuCoder (Gong et al., Apple). Masked diffusion for code; introduces coupled-GRPO (complementary-mask antithetic variance reduction).

## High confidence, not re-fetched [confident]
- `2504.12216` d1: Scaling Reasoning in Diffusion LLMs via RL (Zhao, Gupta, Zheng, Grover). diffu-GRPO + masked SFT; one-step/mean-field log-prob. **The anchor of Thread A.**
- `2502.09992` LLaDA (Nie et al.). 8B masked diffusion base model.
- `2508.15487` Dream-7B. Strong planning.
- `2406.07524` MDLM; `2310.16834` SEDD; `2406.04329` MD4; `2406.03736` RADD (masked diffusion = any-order AR).
- `2505.10446` DCoLT (NeurIPS 2025). Trajectory-level outcome RL, bidirectional "lateral thought."
- `2503.00307` ReMDM. Remasking backward process -> iterative refinement / test-time scaling.
- `2205.14217` Diffusion-LM; `2305.18619` PLAID; `2210.17432` SSD-LM; `2210.08933` DiffuSeq; `2212.11685` GENIE; `2308.07037` Bayesian Flow Networks; `2305.08379` TESS; `2502.13917` TESS-2.
- `2402.05841` Dirichlet Flow Matching (Stark et al.). Discrete Flow Matching (Gat et al., NeurIPS 2024; proceedings, no clean arxiv id to hand - confirm).
- `2311.12908` Diffusion-DPO (Wallace et al.); `2305.13301` DDPO. RL/preference for image diffusion.
- `2505.15809` MMaDA (multimodal); `2510.06303` SDAR (block diffusion x AR).

## Unconfirmed - returned by agents, NOT verified [VERIFY]
Treat as "directions exist" not "these exact papers exist." Several look plausible (the trend is real:
estimator-improvement and step-credit-assignment follow directly from d2/GDPO/DCoLT), but the specific IDs
must be fetched before use. Many are 2026 (post-cutoff).
- Estimator/likelihood: `2510.09541` SPG (sandwiched bounds); `2510.02212` DiFFPO.
- Credit-assignment wave (mostly 2026): `2512.08153` TreeGRPO, `2512.09675` d-TreeRPO, `2602.06462` DISPO, `2605.16342` DACA-GRPO. **All VERIFY.**
- Exact likelihood / factorization (2026): `2603.01367` DUEL, `2603.01563` LFPO, `2603.00045` CoDD, `2602.00792` Latent Shadows.
- Inference-time scaling: `2507.08390` PG-DLM, `2602.01842` PRISM, `2602.01849` Self-Rewarding SMC, `2602.22871` RGS, `2511.05562` IterRef, `2509.25604` RFG.
- Continuous/flow misc: `2503.17361` Gumbel-Softmax FM, `2305.03935` MLE for diffusion ODEs, `2604.15311` LeapAlign, `2509.20624` FS-DFM, `2510.04573` LaDiR, `2602.03769` "Reasoning with Latent Tokens", `2512.15745` LLaDA2.0.
- Surveys (VERIFY): `2508.10875` "A Survey on Diffusion Language Models", `2506.13759` discrete-diffusion survey.

## Note on agent reliability
The three research agents returned ~40 papers; the 12 most load-bearing were fetched and all 12 resolved
correctly (two needed author/title corrections, captured above). The 2026 IDs that were NOT fetched are the
main hallucination risk - the credit-assignment/inference-time "wave" should be re-searched fresh when those
sections are written, since exact IDs/titles there are unreliable.
