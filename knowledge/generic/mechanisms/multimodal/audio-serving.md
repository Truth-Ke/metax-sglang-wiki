---
id: mechanism.multimodal.audio
type: mechanism
domain: multimodal
family: audio
title: Audio Serving
aliases: [ASR serving, speech encoder, audio chunking]
frameworks: [vllm, sglang]
phases: [prefill, frontend]
bottlenecks: [compute, network, queueing]
scope: [operator, engine, frontend]
model_patterns: [multimodal]
priority: P2
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Audio arrives as compressed containers at arbitrary sample rates and channel counts, while a speech model expects one rate, mono, and a bounded clip length.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Audio Serving

## 1. Problem

Audio arrives as compressed containers at arbitrary sample rates and channel
counts, while a speech model expects one rate, mono, and a bounded clip length.
The operator sees three failures: a long recording exceeds the encoder window
and is silently truncated, a burst of uploads blocks the request path while
PyAV decodes, or a streaming transcription revises earlier words and the client
sees duplicated text. Audio serving normalizes, chunks at quiet boundaries,
streams deltas, and bounds decode resources.

## 2. First Principles

Decoded audio is `duration * sample_rate * channels * bytes`; a 10-minute 48 kHz
stereo clip is hundreds of MB. The encoder has a fixed window `W` (30 s for
Whisper/Qwen2-Audio), so a clip longer than `W` needs either truncation,
chunking, or a streaming state. Chunking at an energy minimum avoids cutting
mid-word; the search cost is O(chunk/overlap). Streaming ASR trades latency for
revisions: a chunk of `c` seconds yields a first token after roughly `c` plus
encoder time, and `unfixed_chunk_num` chunks remain revisable.

## 3. Mechanism

Normalize the container to PCM (mono, target rate), enforce size and duration
budgets before decoding where possible, then either encode one window or split
at low-energy points into overlapping chunks. Each chunk is transcribed with
the previous transcript as prefix; a streaming state confirms all but the last
few words and emits only the common-prefix delta, so client-visible text never
goes backwards. In EPD, audio is decoded and encoded on encoder ranks and only
embeddings cross to the language server.

## 4. Algorithm / Dataflow

1. Fetch bytes; validate encoded size and content type.
2. Probe duration/rate/channels if the container allows.
3. Decode to PCM; downmix to mono; resample to the model rate.
4. If longer than one window, split at the quietest point in a search window,
   keeping overlap and guaranteeing forward progress.
5. Encode each chunk (or the single window); map embeddings to placeholders.
6. For streaming, keep a prefix transcript, update confirmations, and emit
   word-level deltas; finalize on the last chunk.
7. In EPD, ship embeddings (plus token counts) to the language-only server.

The CPU decode/resample and the GPU encoder alternate; streaming keeps one
chunk in flight while the previous is emitted.

## 5. Data Structures / Tensor Layout

- `AudioSpec(target_channels=1, channel_reduction=MEAN)` and `MONO_AUDIO_SPEC`; `normalize_audio` returns float PCM.
  `vllm/multimodal/audio.py:55-118`
- `AudioResampler(target_sr, method)` with methods `pyav`, `scipy`, `soxr`,
  `torchaudio`; no-op when rates match within `1e-6`. `vllm/multimodal/audio.py:369-428`
- Chunk list: contiguous slices plus start offsets; SGLang returns WAV chunks
  and offsets from `split_audio_energy_aware`. `python/sglang/srt/entrypoints/openai/audio_chunking.py:27-102`
- `StreamingASRState(chunk_size_sec, unfixed_chunk_num, unfixed_token_num)`
  with `get_prefix_text`, `update`, `finalize`. `python/sglang/srt/entrypoints/openai/streaming_asr.py:27-96`
- `PlaceholderRange(offset, length, is_embed)` maps audio embeddings to prompt
  positions. `vllm/multimodal/inputs.py:122-180`

## 6. Cost Model

- Compute: decode `O(duration)`; resample `O(samples * kernel)`; encoder
  `O(chunks * window^2 d)`; ASR decode `O(output tokens)` per chunk.
- Memory: PCM `duration*sr*4` bytes; mel/features per window; KV per chunk.
- Communication: uploaded container bytes; embeddings in EPD.
- When it helps: long recordings, many concurrent uploads, and streaming sessions where partial text is useful.
- When it does not: clips shorter than one window (chunking adds overhead) or
  offline batch jobs where latency does not matter.

## 7. When It Helps / When It Does Not

- Helps when audio exceeds the encoder window, when uploads would block the
  event loop, and when clients need partial transcripts.
- Does not help when the model already handles long audio with a streaming
  encoder, or when silence detection cuts a continuous utterance badly.
- Chunk overlap improves boundary accuracy but duplicates tokens; cap overlap.

## 8. vLLM Implementation

- `ChannelReduction` supports MEAN/FIRST/MAX/SUM; `AudioSpec` defaults to mono
  mean downmix, with a passthrough spec for already-normalized input. `vllm/multimodal/audio.py:55-118`
- `AudioResampler` defaults to torchaudio, runs with one torch thread and MKLDNN
  disabled to protect forked engine-core processes, and bounds the sinc kernel
  for coprime rate pairs to avoid a huge allocation.
  [912d2e79fe](https://github.com/vllm-project/vllm/commit/912d2e79fe8571ded2fcc6ec669d26429f814d7b)
  [b2bb55ab7d](https://github.com/vllm-project/vllm/commit/b2bb55ab7ddf8506fb7e0db4b6d92f590e878a27)
  `vllm/multimodal/audio.py:187-212,327-428`
- `split_audio` requires 1-D mono, chunks at `sr*max_clip`, searches the final
  overlap for the quietest RMS window, falls back to the hard boundary to
  guarantee progress, and appends the remainder.
  [f91808ae0d](https://github.com/vllm-project/vllm/commit/f91808ae0ddf750acfdeb351fa072c91d4d678fc)
  `vllm/multimodal/audio.py:430-554`
- `AudioMediaIO` enforces `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (25) on encoded
  bytes and threads decode duration (600 s) and byte (256 MiB) budgets into
  PyAV, soundfile, and torchcodec loaders; torchcodec pre-checks duration and handles Vorbis padding.
  `vllm/multimodal/media/audio.py:111-240,292-455,569-660`
- EPD audio: the proxy rewrites audio into metadata-only references for
  Qwen2-Audio, AudioFlamingo3, Ultravox, Qwen2.5-Omni, and Qwen3-Omni; the
  encoder publishes `audio_num_tokens` and feature lengths so the consumer can
  rebuild placeholders without re-decoding. `docs/features/disagg_encoder.md:59-75`
- Encoder CUDA graphs support Qwen3-ASR and the Qwen3-Omni audio tower
  (`FLASH_ATTN`/`TRITON_ATTN`); the conv frontend runs eagerly, budgets count
  encoder output tokens, and the smallest budget is one attention window (104 tokens, 8 s of audio).
  `docs/design/cuda_graphs_multimodal.md:44-47`

## 9. SGLang Implementation

- `load_audio` normalizes URL/base64/file, defaults to 16 kHz mono, sniffs
  container signatures, tries torchcodec `AudioDecoder(sample_rate, num_channels=1)`,
  and falls back to soundfile plus `torchaudio.functional.resample`.
  `python/sglang/srt/multimodal/media_io.py:678-760`
- `decode_audio_container` uses PyAV on the first audio stream, resamples to
  mono `fltp` at `target_sr`, skips undecodable packets (logging counts, not
  contents), flushes the resampler, and concatenates contiguous float32;
  MP4/RIFF/AVI/AMR/EBML signatures are recognized.
  [962c076934](https://github.com/sgl-project/sglang/commit/962c0769341bd1509f7af6fd84f6df078c50bb93)
  `python/sglang/srt/multimodal/audio_from_video.py:20-140`
- Qwen2-Audio has a single fixed 30 s encoder window; longer audio is truncated
  with a warning, not multi-window batched. `python/sglang/srt/multimodal/processors/qwen_audio.py:88-102`
- Whisper loads at 16 kHz, pads to 3000 frames (30 s), and allows exactly one audio input per request.
  `python/sglang/srt/multimodal/processors/whisper.py:174-201`
- Non-streaming long audio is split energy-aware: `SPLIT_SEARCH_WINDOW_S=1.0`,
  `MIN_ENERGY_WINDOW_SIZE=1600` (100 ms at 16 kHz), the cut is the lowest-RMS
  window in the final second, and chunk boundaries match vLLM's algorithm.
  [fb97be4359](https://github.com/sgl-project/sglang/commit/fb97be435969ee5ccbbeca8c3fbdd88051902d21)
  `python/sglang/srt/entrypoints/openai/audio_chunking.py:27-102`
- Streaming ASR sends cumulative prefix chunks (`data[:end]`, not disjoint
  slices), prepends the monotonic emitted transcript (`emitted_text`, not the
  rolled-back confirmed text), and runs one request per chunk;
  `StreamingASRState.update` confirms all but the trailing
  `unfixed_token_num` words and emits only the common-prefix delta, with a `finalize` reconciliation.
  [8b991d98a1](https://github.com/sgl-project/sglang/commit/8b991d98a12c2801c872ba891c3ec570e5c4a6c3)
  `python/sglang/srt/entrypoints/openai/streaming_asr.py:27-121,165-210`
- The realtime WebSocket session builds one `StreamingASRState`, computes
  `chunk_size_bytes = chunk_size_sec * sample_rate * sample_width`, caps the
  PCM buffer by `--asr-max-buffer-seconds` (60), and triggers inference when the
  unprocessed buffer reaches one chunk; state resets per item.
  [a95b4e2e09](https://github.com/sgl-project/sglang/commit/a95b4e2e09eb02631b8ebce5c9d769cd2690b16c)
  `python/sglang/srt/entrypoints/openai/realtime/session.py:186-201,473-477,665-669`
- Adapter streaming configs are hard-coded: Qwen3-ASR 2.0 s / 2 unfixed chunks
  / 5 unfixed tokens, LFM3 0.5 s / 2 chunks.
  `python/sglang/srt/entrypoints/openai/transcription_adapters/qwen3_asr.py:24-31`
  `python/sglang/srt/entrypoints/openai/transcription_adapters/lfm3_audio.py:35-40`
- Audio items spanning multiple prompt runs are chunked and cached per item;
  cached slices concatenate once in request order. `python/sglang/srt/managers/mm_schedule.py:301-308,491-575`
- EPD encoder-side `_flatten_and_load_audios` decodes through the model
  preprocessor and batches audio items for the encoder; `EmbeddingData` carries
  grids, embeddings, and auxiliary metadata to the language-only server.
  `python/sglang/srt/disaggregation/encoder/preprocessor.py:638-677`
  `python/sglang/srt/disaggregation/encoder/receiver.py:453-744`

## 10. Comparison

vLLM treats audio as a first-class media type with an explicit spec, resampler
backend, and energy-aware splitter shared across offline and online paths;
SGLang puts decode and chunking in the OpenAI serving layer, with streaming ASR
state and cumulative-prefix requests. vLLM exposes EPD audio metadata without
re-decoding; SGLang decodes on encoder ranks and transfers embeddings. Neither
maintains codec LM state or a speech-decoder KV cache at this pin.

## 11. Configuration / Compatibility

- vLLM: `--media-io-kwargs` per modality, `mm_device_do_normalize=True`,
  `VLLM_AUDIO_FETCH_TIMEOUT` (10), `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (25), `VLLM_MAX_AUDIO_DECODE_DURATION_S` (600),
  `VLLM_MAX_AUDIO_DECODE_BYTES` (268,435,456), `VLLM_MAX_AUDIO_PREPROCESS_WORKERS` (2).
  `vllm/envs.py:73-86` `vllm/config/multimodal.py:370-383`
- SGLang: `--mm-process-config` (`audio` key), `--limit-mm-data-per-request`,
  `--asr-max-buffer-seconds` (60), `--asr-max-concurrent-sessions` (32),
  `--media-url-max-file-size-mb` (64), `--media-url-timeout`,
  `--allow-local-media-files` (True); streaming chunk sizes are adapter
  constants. `python/sglang/srt/arg_groups/fields/{mm,serving}.py`
- Compatibility: the chunker requires mono 1-D input; a multi-channel file must
  be downmixed first. Streaming assumes the model tolerates prefix text.

## 12. Failure Modes / Diagnostics

- Long audio silently truncated: the model has a single window and no chunker
  is enabled; check for the truncation warning.
- First-token latency too high in streaming: `chunk_size_sec` or
  `unfixed_chunk_num` is too large; lower them at some accuracy cost.
- Duplicate or reordered words: the streaming delta logic saw a non-prefix
  revision; inspect `update`/`finalize` and the adapter's unfixed counts.
- Decode OOM or event-loop stall: byte/duration budgets are too high, or decode
  runs inline; lower limits or move to a worker pool.
- Chunk boundary cuts a word: the quietest-window search is too narrow; widen
  the search window, not the overlap blindly.

## 13. Performance Evidence

- No measured audio latency, throughput, or WER numbers were found in either
  pinned tree. Searched `audio`, `ASR`, `whisper`, `TTFT`, `throughput`,
  `latency` under docs/features, docs/design, tests, and ASR test trees:
  待验证.
- The energy-split constants (`1.0 s`, `1600 samples`) are algorithmic, not measured benchmarks.

## 14. Related Mechanisms

- uses: `mechanisms/request-frontend/multimodal-preprocess.md`.
- related: `video-serving.md` (audio-in-video), `multimodal-runtime.md` (EPD).
- extends: `mechanisms/scheduling/continuous-batching.md` for chunk queues.
- measured_by: `mechanisms/observability/end-to-end-metrics.md`.

## 15. Sources

- vLLM: `vllm/multimodal/{audio.py,media/audio.py,inputs.py}`, `docs/features/disagg_encoder.md`,
  `docs/design/cuda_graphs_multimodal.md`.
- SGLang: `python/sglang/srt/multimodal/{media_io.py,audio_from_video.py,processors/qwen_audio.py,processors/whisper.py}`,
  `python/sglang/srt/entrypoints/openai/{audio_chunking.py,streaming_asr.py,realtime/session.py}`,
  `python/sglang/srt/managers/mm_schedule.py`,
  `python/sglang/srt/disaggregation/encoder/{preprocessor.py,receiver.py}`.
- Commits are linked inline in sections 8 and 9.
