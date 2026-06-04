# Experiment plan: reasoning in continuous diffusion (ELF base)

PRIVATE. Working base = this repo (PyTorch ELF on GPU; `src/` at root). First task family = **Sudoku / Countdown**
(clean verifiable rewards). Build order = **SFT baseline first, then RL**. Grounded in real ELF surfaces
(file:function). See `../CLAUDE.md` for the code map and `PROPOSALS.md` for the why.

## North star
Show that a continuous flow LM (ELF) can be post-trained to *reason*, and that doing RL in the continuous
ODE/SDE formulation gives **lower-variance, cleaner policy gradients** than the discrete-ELBO estimators the
diffu-GRPO field fights with. Small scale throughout (ELF-B, 105M; short sequences; academic GPUs).

---

## Phase 0 — Repro & environment (de-risk the stack)
- Install `requirements.txt` (conda env `elf`, py3.10). Confirm GPU + bf16.
- Run the released eval to confirm parity:
  `NGPU=<n> bash scripts/launch.sh eval src/configs/training_configs/train_owt_ELF-B.yml --checkpoint_path embedded-language-flows/ELF-B-owt-torch --config_override use_bf16=true`
  Expect Gen-PPL ~24, entropy ~5.15. Also run the XSum conditional eval (ROUGE ~36/12/28) to confirm the
  **conditional prompt->answer path** works end to end (this is the path we reuse).
- Deliverable: a one-pager "it runs, numbers match" + the smallest GPU that fits ELF-B train+sample.

## Phase 1 — SFT reasoning baseline (the springboard)
Goal: cast Sudoku/Countdown as conditional generation and fine-tune ELF-B so it solves held-out instances at
a non-trivial rate. Proves continuous ELF can do constrained reasoning and gives the reference policy for RL.

**Data (new).** Build HF `Dataset`s (Arrow, `save_to_disk`) with the T5 tokenizer, in ELF's conditional format
(`data_utils.collate_fn` concatenates `condition_input_ids + input_ids`):
- Sudoku: `condition_input_ids = tok(puzzle_string)` (81 cells, blanks as `.`), `input_ids = tok(solution)`.
  Start with **direct full-grid solution** targets (cleanest); add a CoT/constraint-propagation trace variant
  later as an ablation (the any-order angle, G5).
- Countdown: `condition_input_ids = tok("nums: 3 7 8 12 | target: 24")`, `input_ids = tok(expression)`.
- Keep a held-out test split per task. Short sequences -> set `max_length` ~256, `max_input_length` ~128,
  `pad_token: eos` (like the XSum config).

**Config (new).** Copy `train_xsum_ELF-B.yml` -> `train_sudoku_ELF-B.yml` / `train_countdown_ELF-B.yml`:
point `data_path`/`eval_data_path` at our sets; `max_length`/`max_input_length` as above; keep
`self_cond_prob 0.5`, `label_drop_prob 0.1` (enables CFG later); try `decoder_prob` a bit higher (0.3-0.5,
since exact-match cares about the token head); `optimizer: adamw`, small `blr` (fine-tuning), modest epochs.
**Init from `ELF-B-owt-torch`** (general continuous LM -> reasoning); ablate vs from-scratch and vs
`ELF-B-xsum-torch` (already conditional).

**Eval (new, verifiable).** Replace the BLEU/ROUGE branch in `generation.test_generation_cond` with a
task checker: decode (`_dlm_decode_batch` -> `mask_after_eos`) -> parse -> check. Add `utils/reward_utils.py`:
`sudoku_correct(grid_str)` (rows/cols/3x3 all 1-9, matches givens) and `countdown_correct(expr, nums, target)`
(each number used <= once, evaluates to target). Metric = **solve rate** on held-out + format-valid rate.

**Success criterion.** Solve rate clearly above chance / a format-only baseline on held-out instances; stable
SFT loss; sane samples. This is the SFT reference checkpoint for Phase 2.

**Cost.** ELF-B 105M, seq <=256: SFT is a few GPU-hours; sampling 64-step ODE is cheap.

## Phase 2 — FlowGRPO-Text (the flagship RL, Proposal P1)
Goal: GRPO on the continuous flow using **per-step Gaussian log-probs from an Euler-Maruyama SDE**, with the
verifiable reward; headline = measured gradient variance vs a discrete diffu-GRPO baseline.

**New sampler `sample_with_logprob` (fork `generation_utils._generate_samples_single_batch`).** Drop
`@torch.no_grad()`; discretize the FM velocity as an EM-SDE: the probability-flow ODE `dz=v(z,t)dt` has the
equivalent SDE `dz = [v + (sigma^2/2) s(z,t)] dt + sigma dW`, with the score `s` closed-form for the ELF
Gaussian path `z = t*x0 + (1-t)*sigma0*eps` (so `s = -(z - t*x_hat)/((1-t)^2 sigma0^2)`, using the model's
`x_hat`). Each step: `z_{k+1} = z_k + drift*dt + sigma*sqrt(dt)*eps` -> record `log N(z_{k+1}; mean_k,
sigma^2 dt I)` summed over answer positions (exclude cond via `cond_seq_mask`). The ELF `_sde_step`
restart-churn form is intuition only; write the EM step fresh so the transition is a clean Gaussian.
(Keep CFG / self-cond exactly as `_forward_sample`.)

**New `train_step_rl.py` (fork `train_step.py`).** Per prompt, roll out a group of G answers with
`sample_with_logprob`; reward = `reward_utils` correctness; group-relative advantage `A = (r - mean)/std`;
PPO-clipped ratio of new-vs-old per-step log-probs; KL to the frozen SFT reference (exact-ish via the same
per-step Gaussians). Keep the frozen T5 encoder; only the ELF trunk updates. AdamW, small lr, grad-clip 1.0.

**Baseline for the headline.** A size-matched discrete diffu-GRPO (LLaDA-small) on the same Sudoku/Countdown,
instrumented identically. **Primary metric: policy-gradient variance** at matched reward; secondary: solve
rate vs RL steps (sample efficiency), final solve rate.

**Risks / mitigations.** (a) EM-SDE log-prob variance -> antithetic noise, fewer/larger steps, or the
LangFlow ODE-NLL bound as a fallback estimator (compare). (b) Reward sparsity on Sudoku -> start with easier
instances / partial-credit shaping, or Countdown first. (c) self-cond + gated decoder head must be threaded
through the new sampler exactly (see `train_step.py:200-230`).

## Phase 3 — Cross-cutting & P2 (after P1 works)
- **Continuous-vs-discrete gradient study (G6):** same instrumentation on ELF (continuous) vs LLaDA-small
  (discrete) across sequence length / reward sparsity -> a regime map. Likely the strongest stand-alone result.
- **ODE-DPO (P2):** exact PF-ODE (or ODE-NLL) log-prob for a DPO log-ratio on preference pairs (verifier-
  scored self-play), vs ELBO-DPO and the decoder-head token-log-prob ratio.

---

## Concrete first code artifacts (Phase 1)
1. `src/utils/reward_utils.py` — `sudoku_correct`, `countdown_correct`, parsers.
2. A data-prep script -> Sudoku/Countdown HF datasets (conditional format) + held-out test JSONL.
3. `train_sudoku_ELF-B.yml` / `train_countdown_ELF-B.yml` configs.
4. A task-eval hook (verifiable solve-rate) wired into `generation.py` (replacing BLEU/ROUGE for these tasks).

## Specifics to confirm before Phase 1
- **Init:** from `ELF-B-owt-torch` (recommended) vs from scratch vs `ELF-B-xsum-torch`.
- **Targets:** direct solution (start) vs CoT/constraint-propagation trace (ablation; the any-order angle).
- **Where it runs:** which GPUs (sets batch size, whether DDP is needed).
- **Discrete baseline:** is LLaDA-small RL in scope for the variance headline, or defer to Phase 3?
