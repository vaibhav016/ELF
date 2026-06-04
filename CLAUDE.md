# CLAUDE.md — DLM post-training research (ELF as base repo)

PRIVATE research branch (`vaibhav_testing` on `github.com/vaibhav016/ELF`). Goal: **reasoning /
post-training for continuous diffusion language models**, using **ELF** (Embedded Language Flows,
arXiv:2605.10938) as the base codebase. Not for publication.

**This branch = the PyTorch ELF code at the repo root** (`src/`, `scripts/`, `requirements.txt`) plus our
research docs under `research/`. It is built from the upstream `lillian039/ELF` `pytorch_elf` branch. The
JAX reference implementation is the `main` branch of `vaibhav016/ELF` (and `lillian039/ELF`); file paths in
the docs that say `src/...` refer to **this repo's root** (the PyTorch port).

## Folder layout
- `research/DOSSIER.md` / `RESEARCH-GAPS.md` / `PROPOSALS.md` / `EXPERIMENTS.md` / `citations.md` — the
  literature map, the six distilled gaps, the 3-4 paper proposals, the phased experiment plan, and tagged
  citations. **Read `research/EXPERIMENTS.md` first for what to build, and the rest for the "why".**
- `src/`, `scripts/`, `configs/` — the PyTorch ELF code (the working base). This CLAUDE.md documents it.

---

## What ELF is (in one paragraph)
ELF is a **continuous-time flow-matching language model that operates in a frozen T5-small embedding
space** (dim 512). Text is encoded once by a frozen T5 encoder into continuous embeddings `x0`; the model
learns a velocity field that transports Gaussian noise to `x0` along `t: 0->1`, and **only at the final
step `t=1` discretizes back to tokens** using a decoder/unembedding head that shares the same trunk. Because
generation lives in continuous space, image-diffusion machinery (classifier-free guidance, SDE sampling,
self-conditioning) transfers directly. This is exactly the structure our research wants to exploit for
post-training (tractable ODE/SDE likelihoods, smooth trajectories, built-in guidance).

## Six facts that will trip you up if you forget them
1. **Time convention is reversed from image diffusion: `t=0` is pure noise, `t=1` is clean data.**
   `z = t*x0 + (1-t)*noise*noise_scale` (`sampling_utils.add_noise`), velocity target
   `v = (x0 - z)/(1-t)` (`train_step.py:102`). The net predicts **x (the clean embedding)**, and
   `net_out_to_v_x` derives v. "x-prediction" parameterization.
2. **One shared network, two heads.** `modules/model.py:ELF.__call__` returns `(velocity_output,
   decoder_logits)`. `FinalLayer` = the continuous velocity/x head; the **factored unembedding**
   (`hidden -> 512 -> vocab`, `model.py:142-154`) = the token head, gated by `decoder_step_active` +
   learnable `mode_tokens`. The token head is the *only* place tokens appear.
3. **Training stochastically picks a branch each step** (`train_step.py:loss_fn`): with prob
   `decoder_prob` (0.2 in the OWT/XSum configs) run the **decoder branch** (cross-entropy on tokens at a
   logit-normal-noised latent, `t=1`); else the **denoiser branch** (L2 on velocity at random t). Same
   params learn both denoising and discretization.
4. **Self-conditioning doubles the input channel.** The model input is `[z, x_pred]` (2x512). With prob
   `self_cond_prob` (0.5) an initial `x_pred` estimate (stop-grad) is fed; else zeros. There is also an
   in-context **self-cond CFG** (`num_self_cond_cfg_tokens=4`, scale tokens prepended).
5. **Conditional generation = prompt->answer, and it is already implemented.** The condition (source)
   tokens are prepended to the target; `cond_seq_mask` marks them; the frozen-T5 `encoder_attention_mask`
   makes condition tokens attend only to each other; during denoising `restore_cond` keeps the condition
   embeddings clean and the loss is only on the answer region. `label_drop_prob` drops the condition for
   CFG. **This is our reasoning interface: question = condition, CoT+answer = the denoised region.**
6. **Sampling/eval use the EMA weights** (`ema_params1`), not the live params (`_setup_generation:225`).
   The live params are what an RL/SFT loop updates.

---

## Repo map (`code/src/`)
- `train.py` — entry point. Parses `--config`, `--config_override k=v`, `--resume`; builds model +
  `TrainState`, optimizer (Muon default), pmaps `train_step` over devices (`axis_name="batch"`,
  `donate_argnums=(0,)`), runs the epoch loop, periodic generation/eval, orbax checkpointing + auto-resume.
- `train_step.py` — **the per-device training step and the flow-matching objective** (dual branch, self-
  cond, CFG, EMA update on optimizer steps). This is the file to fork for SFT/RL objectives.
- `generation.py` — `test_generation_uncond` / `test_generation_cond`: batched sampling + metrics
  (Gen-PPL / BLEU / ROUGE), writes `all_generated_*.jsonl`.
- `eval.py` — load a checkpoint and run `run_generation` only (no optimizer). How we will run task eval.
- `modules/model.py` — the `ELF` Flax transformer + `ELF_B/M/L` factories. ELF-B = depth 12, hidden 768,
  12 heads (~105M); M = 342M; L = 652M. Prefix tokens: time(4) + self-cond-CFG(4) + model-mode(4).
- `modules/layers.py` — RMSNorm, QK-normed `Attention`, `SwiGLUFFN`, `TextRotaryEmbeddingFast` (RoPE that
  skips prefix tokens), `TimestepEmbedder`, `BottleneckTextProj` (512->128->hidden), `FinalLayer` (velocity head, zero-init).
- `modules/t5_encoder.py` — frozen JAX T5 encoder; `get_encoder("t5-small")` -> `d_model=512`. Never trained.
- `utils/sampling_utils.py` — **the FM math**: `add_noise`, `sample_timesteps` (logit-normal/uniform),
  `net_out_to_v_x`, `restore_cond`, `_ode_step` (Euler), `_sde_step` (restart-style churn:
  `t_back = (1-gamma*h)*t`, inject noise, forward step; `gamma=0` -> ODE). **The RL log-prob hook lives here.**
- `utils/generation_utils.py` — `_generate_samples_single_batch` (jitted `lax.scan` over t-steps; **last
  step always ODE**), `_dlm_decode_batch` (run decoder head at `t=1`, `argmax` -> token ids),
  `_make_pmap_pair`. Note: the scan keeps **no per-step log-prob bookkeeping** — RL needs a new sampler.
- `utils/data_utils.py` — HF-datasets loading + the **collator** (`collate_fn`): concatenates
  `condition_input_ids + input_ids`, builds `encoder_attention_mask / attention_mask / cond_seq_mask`.
  `load_jsonl_dataset` reads `{input, output}` JSONL for eval.
- `utils/encoder_utils.py` — `encode_text(...)` (frozen T5 + `(x - latent_mean)/latent_std`),
  `build_self_attn_cond_masks`.
- `utils/metrics_utils.py` — `Metrics.record_generative_perplexity` (Gen-PPL + unigram entropy under a
  Flax causal LM, default GPT-2-large), `compute_bleu`, `compute_rouge`.
- `utils/checkpoint_utils.py` — orbax/flax save+load (stores `params, ema_params1, opt_state, step, epoch,
  dropout_rng`), HF upload, `load_encoder_checkpoint` (.pkl).
- `utils/train_utils.py` — `TrainState` (flax train_state + `dropout_rng, ema_params1, epoch`),
  `get_optimizer` (Muon/AdamW, `clip_by_global_norm(1.0)`, `optax.MultiSteps` for grad-accum),
  `create_learning_rate_fn` (warmup + constant/cosine).
- `configs/` — `config.py` (the `Config` dataclass + YAML loader + `--config_override`), `training_configs/*.yml`,
  `sampling_configs/*.yml`.

## Data format (how to add a reasoning dataset)
HF `Dataset` (Arrow), pre-tokenized with the T5 tokenizer.
- **Unconditional**: each row `{input_ids}` (tokens to generate).
- **Conditional (our case)**: each row `{condition_input_ids, input_ids}` = (prompt tokens, target tokens).
  For reasoning: `condition_input_ids = tok(question)`, `input_ids = tok(CoT + "\n#### " + answer)`.
- JSONL eval: one `{"input": ..., "output": ...}` per line; point `eval_data_path` at the `.jsonl`.
- Sequence budget: configs use `max_length` (e.g. XSum 1088) with `max_input_length` (1024) for the prompt,
  leaving the rest for the answer. For GSM8K-style we'd set a smaller `max_length` (e.g. 256-512) with
  `max_input_length` ~128 for the question and the remainder for CoT+answer.

## Run commands (from `code/src/`)
```bash
# eval a released checkpoint (sanity)
python eval.py --config configs/training_configs/train_owt_ELF-B.yml \
    --checkpoint_path embedded-language-flows/ELF-B-owt
python eval.py --config configs/training_configs/train_xsum_ELF-B.yml \
    --checkpoint_path embedded-language-flows/ELF-B-xsum
# train (SFT-style) on a config
python train.py --config configs/training_configs/train_<task>_ELF-B.yml
```
Default ELF-B OWT pretraining: `max_length 1024, latent_std 0.2, denoiser_p_mean -1.5, denoiser_noise_scale
2.0, decoder_prob 0.2, self_cond_prob 0.5, muon, blr 1e-3, gbs 512, 5 epochs, ema 0.9999`. Released
checkpoints (HF `embedded-language-flows`): ELF-B/M/L-owt, ELF-B-de-en, ELF-B-xsum.

---

## Hooks for our post-training research (the bridge to experiments)
ELF gives, out of the box, the three things the discrete-DLM RL field struggles to get (see `RESEARCH-GAPS.md`):
1. **A prompt->answer interface** (conditional mode) -> cast GSM8K/Countdown/Sudoku as condition=question,
   target=CoT+answer; SFT reuses `train_step` denoiser+decoder branches + a new dataset. (Maps to all proposals.)
2. **A token distribution at `t=1`** via the decoder head (`_dlm_decode_batch`) -> verifiable-reward decode,
   and a *factorized, order-free* sequence token-log-prob (a second, cheap log-prob estimator to compare against).
3. **A stochastic sampler + guidance** (`_sde_step`, CFG, self-cond CFG) -> the substrate for Flow-GRPO-style
   policy gradients and reward-guided test-time scaling.

### What we must ADD (not present in the repo)
- **A sampler that records per-step log-probs.** The current `lax.scan` sampler keeps none. For a proper
  Flow-GRPO objective we re-derive an Euler-Maruyama SDE from the FM velocity: the probability-flow ODE
  `dz = v(z,t) dt` has an equivalent SDE family `dz = [v + (g^2/2) s(z,t)] dt + g dW`, where the score
  `s` is closed-form for the Gaussian FM path in terms of `(z, v, t)`. Each step is then a tractable
  Gaussian `z_{k+1} ~ N(mean(z_k), g^2 dt)`, so `log pi(trajectory) = sum_k log N(...)` -> the GRPO ratio.
  (`_sde_step`'s restart-churn form is NOT directly this; it injects noise before the velocity eval. Use it
  for intuition, write the EM-SDE fresh.)  This is **Proposal P1**, made concrete on ELF.
- **A reference-policy copy + exact/approx KL.** Continuous path -> KL is far cleaner than discrete ELBO KL.
- **A reward function** (host-side decode->check): GSM8K numeric exact-match; Countdown/Sudoku validity.
- **An RL train step** (fork `train_step.py`): sample group of answers per prompt, score, GRPO advantage,
  policy-gradient on the recorded log-probs. Keep the frozen T5 encoder; only ELF trunk updates.
- **For P2 (ODE-DPO):** exact PF-ODE (or LangFlow-style ODE-NLL) log-prob for the DPO log-ratio; compare to
  an ELBO/decoder-head ratio.

### Hazards / gotchas for an RL loop
- **Sampling is jitted `lax.scan` with no log-prob carry** -> write a new sampler; do not retrofit the jit.
- **pmap everywhere** (`axis_name="batch"`): rewards/advantages must be computed per-device-batch or gathered;
  unreplicate before checkpointing; group-relative baselines must be formed within the sharded layout.
- **EMA vs live params:** eval samples from `ema_params1`; RL updates live `params`. Decide the reference
  policy explicitly (frozen SFT copy is cleanest for KL).
- **Self-conditioning doubles channels** (`[z, x_pred]`) and the **decoder head is gated** — both must be
  threaded through the new sampler/loss exactly as in `train_step`/`generation_utils`.
- **Grad accumulation** (`optax.MultiSteps`) updates the optimizer every K steps; align reward/advantage
  cadence and the EMA update (`is_optimizer_step` in `train_step.py:245`).
- **Optimizer:** Muon is the pretraining choice; for RL fine-tuning prefer AdamW at small lr (config switch).

### WORKING BASE = this repo (PyTorch ELF, decided)
We build on the **PyTorch port** (this branch, from `lillian039/ELF` `pytorch_elf`), on **GPU**. The JAX
implementation (upstream `main`) stays as the reference; the FM math is identical between them. Key PyTorch facts:
- Runs on GPU with **DDP + bf16 autocast** (`use_bf16`) and optional `torch.compile` (`use_compile`).
  ELF-B ~4 h/epoch on 8xH200 for OWT; our Sudoku/Countdown SFT is far smaller/faster.
- **PyTorch-converted checkpoints**: `embedded-language-flows/ELF-{B,M,L}-owt-torch`, `ELF-B-{xsum,de-en}-torch`.
- Run via `scripts/launch.sh {train|eval} <config> [--config_override k=v]` (`NGPU=8 bash scripts/launch.sh ...`).
- Same files as JAX, plus `utils/muon_utils.py` (Muon in PyTorch) and `scripts/eval_ppl.py` (standalone PPL).
- **The sampler is a plain Python `for`-loop** under `@torch.no_grad()`
  (`utils/generation_utils.py:_generate_samples_single_batch`) — fork it into a log-prob-recording,
  grad-enabled EM-SDE sampler for RL. `_dlm_decode_batch` (argmax at `t=1`) is the verifiable-reward decode.
- `train_step.py` does **per-example branch mixing** (each row picks decoder/denoiser via Bernoulli, one
  forward, masked CE+L2). Self-cond input is `[z_mixed, sc_half]`. This is the file to fork for SFT/RL.
- EMA via `utils/train_utils.ema_update`; optimizer step + grad-clip(1.0) every `grad_accum_steps`.

(The JAX repo is TPU-first, `requirements.txt` pins `jax[tpu]`; we are not using it for experiments.)

---

## Which proposals map onto ELF (see PROPOSALS.md)
- **P1 (flagship): FlowGRPO-Text** — EM-SDE sampler with per-step Gaussian log-probs + GRPO on verifiable
  rewards; the headline metric is *measured gradient variance* vs a discrete diffu-GRPO baseline. ELF is the
  ideal base: continuous, ~105M, conditional, with SDE+CFG already present.
- **P2: ODE-DPO** — exact-likelihood DPO using ELF's PF-ODE / ODE-NLL log-prob; compare against ELBO-DPO and
  the decoder-head token-log-prob ratio.
- **P3 (discrete control/baseline)** — the bias/variance theory needs a *discrete* DLM (LLaDA-small) as the
  comparator; ELF is the continuous arm of the cross-cutting study (G6).
- **CCDD `2510.03206`** is the nearest prior "latent reasoner" — the baseline to beat for any reasoning claim.
