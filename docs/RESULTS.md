# VoiceGuard — Evaluation Results

> Canonical results live in the [README](../README.md#-results) and
> [CHANGELOG](../CHANGELOG.md). This file is a concise summary.

## The new detector: Arabic, shouting and phone sound (31 December 2026)

A second detector, **W2V-BERT 2.0 with a small attention head, scoring pieces of 4 s** (`w2v_bert`), is trained for Arabic, for people who shout or stand far from the phone, and for sound that went through a phone's loudspeaker. It answers "not sure" between two lines instead of guessing. Every mark was written down before its test.

| Test | New detector | Earlier detector v9c |
|---|---|---|
| ArA-DF 2026 contest tests, equal error rate ³ | **2.2% and 1.7%** | not measured |
| ArFake (Emirati), equal error rate | **2.7%** | |
| Real clips of Emirati TV called fake | **1 of 627** | 276 of 627 |
| Clones from XTTS and IndexTTS-2 caught (whole clips) | **100 and 100 of 100** | 90 and 97 of 100 |
| ElevenLabs v4, voices kept out of the training | **1,073 of 1,073** | |
| People shouting at home (BERSt, 10 sealed people), called fake | **0 of 81** stretches (43 before this version) | |
| Strong anger, 24 actors never trained on (RAVDESS), called fake | **0 of 96** (31 before) | |

³ The contest's published baseline of the same type as v9c (XLS-R with AASIST): 14.5% and 27.1% ([arXiv 2610.08844](https://arxiv.org/abs/2610.08844)).

**Weak spots:** music behind a voice (13 of 100 real voices with film music called fake), some Arabic systems (AFAD: 475 of 600 AI clips caught). It has **not** been measured on the official ASVspoof 2021 LA evaluation yet; the figures below are those of v9c. **The model files are not published**: parts of the training data are licensed for research only.

The phone version of it, with all its marks: [`mobile/android/RULE.md`](../mobile/android/RULE.md).

## Detection (official ASVspoof 2021 LA, full 181,566-trial eval)

> **Single source of truth:** [`RESULTS_canonical.md`](RESULTS_canonical.md),
> auto-generated from the official-eval JSONs (with 95% bootstrap CIs and the
> corrected minDCF). The table below is a human-readable summary kept in sync with it.

_Reproduced from the official FLAC via `run_official_eval.py`. The deployed **v9c**
eval EER was re-verified to four decimals on 2026-06-10: **2.84% [95% CI 2.67–3.02]**._

| Model | EER (eval) | EER (full-pool) | Catches modern clones | Notes |
|-------|:----------:|:---------------:|:---------------------:|-------|
| **XLS-R + AASIST — v9c (DEPLOYED)** | **2.84%** [2.67–3.02] | 8.21% | ✓ all + ElevenLabs 96% | production: low EER *and* clones |
| XLS-R + AASIST — v7 (prior production) | 3.38% | 8.60% | ✓ all families ≥96.7% | robustness-first, superseded by v9c |
| XLS-R + AASIST (Kokoro-parent) | 2.61% | 8.21% | ✗ misses IndexTTS-2 | EER-only headline checkpoint |
| XLS-R + AASIST — v8 (EER-opt) | 2.49% | 9.91% | ✗ Kokoro→62.5% | lowest official EER, weaker clones |
| Wav2Vec2-large | 3.09% [2.94–3.27] | 7.07% | — | baseline |
| WavLM-base-plus | 3.14% [2.92–3.33] | 8.52% | — | baseline |
| WavLM-large | 2.29% [2.16–2.46] | 9.52% | — | baseline (lowest official EER; no clone-coverage figure in the repo) |
| XLS-R + AASIST (aug) | 2.65% [2.48–2.84] | 9.05% | — | baseline |
| DSFNet-V2 / DSFNetTiny (edge) | — | 12.67% / 8.47%* | — | own dual-stream; *balanced-mirror EER |

Metrics: F1 ≈ 0.96, ROC-AUC ≈ 0.97. minDCF uses the corrected estimator
(`p_target=0.05`; an earlier inverted cost model that pinned it ≈1.0 was fixed — see
[`RESEARCH_RIGOR_PLAN.md`](RESEARCH_RIGOR_PLAN.md) Phase 0.3); v9c minDCF = 0.229.
**v9c is deployed**: it recovers most of v7's EER gap *and* catches every modern clone
family plus premium TTS.

## Held-out clone detection (speaker/text-disjoint, first 3 s of each clip)

100 clips each for real, XTTS v2 and IndexTTS-2; 120 for ElevenLabs-v3; 8 for Kokoro.

| Family | v9c (deployed) | v7 (prior) |
|--------|:--------------:|:----------:|
| real-pass | 96% | 97% |
| Kokoro-82M | 8 of 8 | 8 of 8 |
| XTTS v2 | 100% | 100% |
| IndexTTS-2 | 97% | 96% |
| ElevenLabs-v3 (OOD premium) | 96% | 85% |

v9c supersedes v7: same clone coverage, lower official EER, and it now also catches
premium commercial TTS (ElevenLabs) that v7 only partly flagged.

**Where the ElevenLabs-v3 figure comes from.** The 96% above is the v9c held-out
ElevenLabs-v3 evaluation, rounded; the README Results table gives the unrounded
**95.8%** (first recorded in commit `b394e62`, "unseen ElevenLabs-v3 95.8%").
`scripts/clone_score_distributions.py` scores only the real / XTTS / IndexTTS-2
families, and the per-clip ElevenLabs-v3 scores are not committed, so this row
cannot yet be regenerated from the repository. The training
log records 120 clips.

**How far these numbers can be trusted.** The real and ElevenLabs-v3 clips also chose
the checkpoint: training kept the epoch with the best `min(real-pass, ElevenLabs-v3)`,
and only 1 of 8 epochs passed the gate (real-pass was 74–85% in the others). They are
therefore selection results and probably optimistic. ElevenLabs-v3 itself was not in
training, but two older ElevenLabs voices were (Turbo v2.5 and v2 Multilingual).

## As the API scores it (whole clips, measured 2026-12-29)

`/detect` scores the whole clip, not a 3 s crop. v9c through that code path:

| Set | Right |
|-----|:-----:|
| Held-out real | 96 of 100 |
| Held-out XTTS v2 | 90 of 100 |
| Held-out IndexTTS-2 | 97 of 100 |
| Held-out Kokoro | 8 of 8 |
| Clones not used before (38 IndexTTS-2, 20 Kokoro, 14 XTTS) | 70 of 72 |
| Real, audiobook readers never trained on (LibriSpeech test-clean) | 59 of 60 |
| Real, everyday English recordings (FLEURS `en_us`) | 32 of 40 scored; 60 more refused as too quiet |
| Real Arabic speakers (FLEURS `ar_eg`, read standard Arabic) | 76 of 80 |
| Arabic AI voice, Piper `ar_JO-kareem` | 29 of 40 |
| Arabic AI voice, `facebook/mms-tts-ara` | 3 of 40 |
| English AI voice, Piper `en_US-ryan` (control) | 40 of 40 |

Scoring only 3 s caught slightly more clones but called more real people fake on
recordings not used before (12 against 8 of 100, volume levelled), so whole clips stay.

## SM2026 classical baseline

Enhanced+XGBoost on `osr_features.csv` (474 samples, 5-fold CV): **F1 = 0.9500**
(published, IEEE SM2026).

## Out-of-distribution & real-world robustness

_Historical: these are the figures for the checkpoint deployed at v1.0.0
(`xlsr_aasist_realworld_v2`; see the CHANGELOG `[1.0.0]` entry), superseded by the
v9c held-out results above._

| Metric | Value |
|--------|:-----:|
| IndexTTS2 detection | 100% |
| Kokoro-82M (flow-matching) detection | 93.3% |
| Genuine-voice pass-rate | 90% |
| Real-world harness (avg) | real-pass 87.5% / fake-detect 90.3% |

## Edge

DSFNetTiny (554K params) → ONNX INT8 **0.62 MB**, CPU p50 **30 ms**, trained weights
with **8.47% balanced-mirror EER** (not comparable to the official-eval EERs above).
It is a separate model from the deployed v9c. The edge script's own benchmark
(`edge/README.md`, NumPy mel front-end + ONNX on x86) reports p50 67.7 ms.

## Adversarial robustness (negative result)

The deployed model is fragile to PGD (ε=0.01): clean acc 90.7% → PGD acc 0%. A
frozen-backbone head-only adversarial fine-tune did **not** confer PGD robustness
and regressed real-world detection, so it was not promoted. True robustness needs
backbone adversarial fine-tuning — future work.
