# VibeVoice-1.5B Model Runner V2 Online Qualification Evidence (2026-11-28 / 2026-11-29)

Evidence package for `vllm-project/vllm-omni#9105` (and VibeVoice CUDA MRv2 in `#9387`).

- **Evaluated production code commit:** `09437f7baed77f3374cfe7086514f8c9adfce1ac`
- **PR documentation-only head (verified by recipe + CI runs):** `4b406edc31dbbad23932c347ccdb6d222866c79b` (modifies only `recipes/Microsoft/VibeVoice-1.5B-H100.md` and `docs/serving/speech_api.md` on top of `09437f7ba`)
- **Runtime environment:** Python 3.12.13, vLLM 0.34.0 (Model Runner V2), torch 2.14.0+cu130, Transformers 5.22.2, diffusers 0.42.0, flashinfer-python 0.7.3, NVIDIA H100 80GB (CUDA 13.0, driver 580.65.06)
- **Co-residency disclosure:** `exclusivity_declared: false` (co-resident idle foreign processes held ~34.3 GiB VRAM on GPU0–2; continuous `nvidia-smi pmon` logs in `phase_c_20261128_121852/*.pmon` and `wrap_20261128_162214/perf.pmon` confirm **0% foreign SM utilization** throughout all runs)

## Contents

1. **`phase_c_20261128_121852/`** — Full Seed-TTS-Eval EN (1,088) & ZH (2,020), non-streaming + streaming PCM (`0` request failures, `0` empty audio across 6,216 utterances; `1` Paraformer ASR failure in ZH streaming), plus online GPU memory probe (`12.30 GiB` startup -> `12.31` B1 -> `12.32 GiB` B4/`long4` -> `0.0 MiB` post-shutdown). Generated WAVs (~6.7 GB) are hashed in `en/*_wav_sha256.txt` and `zh/*_wav_sha256.txt`.
   - **Outlier note:** Median WER is `0.0000` on all four MRv2 runs. EN non-streaming mean WER (`0.0858`) is driven by one unseeded repetition outlier (`common_voice_en_487077-common_voice_en_487076`, WER `40.18`); excluding that single item yields mean WER `0.0489` (`n=1,087`).
   - **HF reference provenance note:** Carried-forward HF reference rows (`2026-10-19`, Transformers 5.19.0 / torch 2.13.0) match checkpoint `config.json` SHA and EN/ZH `meta.lst` SHAs, but archived `freeze_hf.txt` blobs were 0 bytes, so strict environment-freeze reuse is not certified.
2. **`wrap_20261128_162214/`** — Unseeded online concurrency sweep (`c=1/4/16`, 32 EN items/cell, deploy defaults `max_num_seqs: 4`, 0 failures, throughput `2.53 -> 8.74 -> 9.05` WAV and `2.66 -> 8.75 -> 9.01` PCM audio-s/s, flat `12.32 GiB` VRAM), invalid-media HTTP 400 check, and distinct-voice multi-speaker demos (`demos/{A1,A2,B,C,D,clone1..4}.wav` + `*.mapping.json` + `*.words.json`). Note: mean-pooled WavLM nearest-clone is a proxy, not proof of perceptual speaker identity.
3. **`final_ci_recipe_20261129/`** — Normal-user offline + online recipe E2E test and local CI-equivalent static, CPU, Buildkite, 2-GPU RNG, and H100 merge E2E logs at `4b406edc3`.
