---
id: mechanism.multimodal.video
type: mechanism
domain: multimodal
family: video
title: Video Serving
aliases: [video VLM, frame sampling, video token pruning]
frameworks: [vllm, sglang]
phases: [prefill, frontend]
bottlenecks: [compute, hbm-bandwidth, network, hbm-capacity]
scope: [operator, gpu, engine]
model_patterns: [multimodal]
priority: P2
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A video is thousands of frames and millions of pixels; naively encoding all of them explodes TTFT and KV capacity.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Video Serving

## 1. Problem

A video is thousands of frames and millions of pixels; naively encoding all of
them explodes TTFT and KV capacity. The operator sees requests that time out
during decode, GPU memory spikes from frame buffers, and visual token counts
that vary by orders of magnitude between clips. Video serving bounds the work
by sampling frames, capping pixels per frame, pruning redundant tokens after
the tower, and sharding decode across ranks.

## 2. First Principles

For a clip of `F` frames, sampled to `f`, at `H x W` with patch `p` and merge
`m`, tokens are `f * H*W/(p^2*m^2)`. Decode cost is proportional to `F` (or to
the bytes read if random access is supported), encoder cost to `f * N_frame^2`,
and LLM prefill to the token count. The frame budget is therefore a three-way
trade: `f` controls temporal fidelity, pixels control spatial fidelity, and the
token budget caps total cost. EVS-style pruning keeps `max(tokens_per_frame,
(1-q)*total)` tokens, so `q` directly trades accuracy for TTFT.

## 3. Mechanism

Decode only the sampled frame indices, not the whole container when the codec
allows seeking. Clamp each frame to a pixel cap and charge the decoded bytes to
a media budget. Encode frames in batches, then optionally prune tokens across
the temporal axis by similarity, keeping the first frame and the least similar
frames. Rewrite the prompt placeholders to the post-prune length before the
tower runs, so prompt length and embedding length agree. In a disaggregated
encoder, split frame decode across ranks and reassemble embeddings.

## 4. Algorithm / Dataflow

1. Fetch the container; read duration, fps, and frame count metadata.
2. Choose sample indices from `num_frames`, `fps`, or `max_duration`; cap at the model's max frames.
3. Decode only those indices; enforce per-frame pixel limits and charge bytes.
4. Resize each frame to the model grid; stack to `TCHW`.
5. Optionally prune tokens with EVS or VidCom2 and rewrite placeholders.
6. Batch frames per request (or across requests) through the vision tower.
7. Splice embeddings into the prompt and prefill.
8. In EPD, decode frames on encoder ranks and transfer embeddings to the language-only server.

Steps 2-4 are IO/CPU; step 6 is the GPU cost center; step 8 is the network
boundary.

## 5. Data Structures / Tensor Layout

- Sampled indices: integer array from `np.linspace(0, total-1, n)`. `vllm/multimodal/video.py:129-136`
- Frame batch: `TCHW` tensor (SGLang returns `TCHW` from
  `preprocess_video_sync`), or per-frame `pixel_values` + `grid_thw` in vLLM.
  `python/sglang/srt/multimodal/qwen_vl_media_processing.py:153-200`
- Retention mask: `(T, H/merge, W/merge)` boolean, flattened for top-k. `vllm/multimodal/video_prune/evs.py:16-92`
- SGLang `EVSEmbeddingResult(embedding, num_tokens_per_frame)`.
  `python/sglang/srt/multimodal/evs/evs_module.py:84-191`

## 6. Cost Model

- Compute: decode `O(F)` or `O(bytes)`; encoder `O(f * N^2 d)`; pruning
  `O(f * N * d)` similarity; LLM prefill `O(tokens * d^2)`.
- Memory: decoded frames `f*H*W*C`; embeddings `tokens*d`; KV `tokens`.
- Communication: container bytes in; embeddings over the encoder link in EPD.
- When it helps: long clips, high fps, repeated clips, and multi-video requests.
- When it does not: very short clips where decode and transfer dominate, or
  when pruning removes tokens the task needs (fine-grained motion).

## 7. When It Helps / When It Does Not

- Helps when temporal redundancy is high (static scenes, talking heads) and
  when the frame budget, not the model, is the binding constraint.
- Does not help when the task needs every frame (sports, surgery) or when the codec cannot seek and decode dominates.
- Pruning trades accuracy: EVS reports lower TTFT with lower Video-MME scores
  as `q` rises; pick `q` from an accuracy budget, not from latency alone.

## 8. vLLM Implementation

- Generic temporal sampling is `np.linspace(0, total_frames-1, num_frames)`; the
  OpenCV backend reduces the count by `num_frames` or `floor(duration*fps)`,
  whichever yields fewer frames, then samples uniformly. `vllm/multimodal/video.py:129-136,210-246`
- `VideoBackend.load_bytes` takes `num_frames`, `fps`, `max_duration` (300 s),
  and a `backend`; the registry includes `opencv` and a GPU `deepstream` codec,
  with torchcodec/pynvvideocodec selected per request. `vllm/multimodal/video.py:44-105,206,248-270`
- `check_frame_pixel_limit` rejects frames above `VLLM_MAX_IMAGE_PIXELS`;
  `charge_sampled_frames` charges `num_frames * w * h * bytes` through the media-memory admission path.
  `vllm/multimodal/video_decoders/base.py:31-40,76-86`
- The torchcodec decoder checks the pixel limit, computes sample indices,
  charges the sampled frames, and decodes only those indices; GPU decode returns a CUDA tensor.
  `vllm/multimodal/video_decoders/torchcodec.py:30-60`
- EVS pruning retains `max(tokens_per_frame, int(total*(1-q)))` tokens, keeps
  frame 0, scores consecutive-frame cosine dissimilarity, and takes the top-k;
  VidCom2 uses Gaussian attention variance with a one-token-per-frame floor.
  [392edee34a](https://github.com/vllm-project/vllm/commit/392edee34a008af2453d936cb3cdbd97842984a7)
  [60915c972c](https://github.com/vllm-project/vllm/commit/60915c972ccf0fa5a1993fef15a8bb667dbaa0f6)
  `vllm/multimodal/video_prune/evs.py:16-92` `vllm/multimodal/video_prune/vidcom2.py:19-90`
- Qwen3-VL applies the retention mask inside `gpu_sync_allowed()` (pruning
  intentionally synchronizes), derives per-frame token counts from the mask,
  and rewrites placeholder ids to the final length. `vllm/model_executor/models/qwen3_vl.py:2335-2375`
- Per-video hashes are rehashed with per-video kwargs, and EPD partitioning
  requires exactly one raw video with data; the encoder and consumer must hash the same partition.
  [612b02ef61](https://github.com/vllm-project/vllm/commit/612b02ef61124d4379e8da589f292197be587b44)
  `vllm/multimodal/processing/processor.py:1492-1518,1600-1670`
- EPD encoder-only video IO can use GPU NVDEC
  [22258a26bc](https://github.com/vllm-project/vllm/commit/22258a26bc090bccf5473cf681bbe9bac41bd035).
  Separately, `--mm-ipc-gpu-memory-gb` (default 0) sequesters GPU memory in the
  frontend for multimodal work such as hardware decode, carved from KV.
  `vllm/config/multimodal.py:494-503`
- `DynamicVideoBackend` clamps the clip to `max_duration` before sampling and decodes only the selected indices.
  `vllm/multimodal/video.py:702-768`
- Model-specific backends (Qwen2-VL, Qwen3-VL, GLM46V, Molmo2, ...) override
  sampling for timestamp/fps semantics; the loader is auto-selected from the HF video processor name.
  [f8e9c56d15](https://github.com/vllm-project/vllm/commit/f8e9c56d1587b2eb5599800aa907e091ec9a8182)
  `vllm/multimodal/video.py:102-105,378-438`

## 9. SGLang Implementation

- `smart_nframes` accepts `nframes` (rounded to `FRAME_FACTOR=2`) or `fps`
  (default FPS, min/max clamped by 2, capped by `FPS_MAX_FRAMES=768` and total
  frames), computes `total_frames/video_fps*fps`, and rejects frames outside `[2, total]`.
  `python/sglang/srt/multimodal/qwen_vl_media_processing.py:105-151`
- Video token budget constants: `VIDEO_TOTAL_PIXELS` from env
  `VIDEO_MAX_PIXELS` (default `128000*28*28*0.9`), `VIDEO_MIN_PIXELS=128*28*28`, `VIDEO_MAX_PIXELS=768*28*28`; per-frame max pixels is
  `max(min(video_max_pixels, total_pixels/nframes*2), int(min_pixels*1.05))`.
  `python/sglang/srt/multimodal/qwen_vl_media_processing.py:17-30,153-200`
- `load_video` wraps the source in `VideoDecoderWrapper(device="cuda"|"cpu")`;
  the wrapper tries torchcodec's CUDA backend, falls back by dropping `device`,
  and parallel-decodes indices across threads with a per-thread CUDA device.
  `python/sglang/srt/multimodal/media_io.py:1053-1073` `python/sglang/srt/utils/video_decoder.py:21-196`
- Multi-span video items take the full encoder path and are encoded per request;
  they are never partially encoded around a chunk boundary. Single-span image-like items batch across requests.
  `python/sglang/srt/managers/mm_schedule.py:598-709`
- EVS: `EVSConfig(video_pruning_rate, spatial_merge_size=1)` asserts
  `0 <= rate < 1`; `evs_video` skips single-frame videos, computes
  `max(tokens_per_frame, int(total*(1-q)))`, keeps frame 0 via `255*ones`, and
  returns per-frame token counts so the prompt length matches.
  [bebd625ba1](https://github.com/sgl-project/sglang/commit/bebd625ba145a1070d2636d3f56a86b195254df2)
  `python/sglang/srt/multimodal/evs/evs_module.py:84-191` `python/sglang/srt/multimodal/evs/evs_core.py:23-180`
- `EVSProcessor` sizes placeholders for the post-pruning length before the ViT runs, splitting EVS from non-EVS items.
  [bebd625ba1](https://github.com/sgl-project/sglang/commit/bebd625ba145a1070d2636d3f56a86b195254df2)
  `python/sglang/srt/multimodal/evs/evs_processor.py:30-138`
- EPD encoder ranks shard video decode in 2-frame units across `attn_tp_size`
  ranks, agree with `all_reduce(MIN)`, scale per-rank `max_image_tokens` by the
  local index fraction, and pass `_dp_meta` for reassembly.
  [97c6978369](https://github.com/sgl-project/sglang/commit/97c6978369ac1e04c91fcc01c98acc25129a6000)
  `python/sglang/srt/disaggregation/encoder/preprocessor.py:440-525`
- `extract_audio_from_video_bytes` optionally extracts mono 16 kHz audio from a
  video container, returning None for silent videos. `python/sglang/srt/multimodal/audio_from_video.py:142-160`
- EVS is model-config driven (`video_pruning_rate` in `config.json`; 0.7 means
  about 30% retained) and does not support models with positional embeddings such as Qwen2.5-VL, per its README.
  `python/sglang/srt/multimodal/evs/README.md:7`, `:13-42`

## 10. Comparison

vLLM separates sampling (per-backend), decoding (opencv/GPU codecs), media
charging, and pruning (EVS/VidCom2) into composable modules, with per-video
kwargs partitioning for EPD. SGLang keeps video inside the model processor
(`smart_nframes`, per-frame pixel budget), uses a GPU-first decoder wrapper,
and integrates EVS into the model's embedding path. Both bound tokens with a
`(1-q)` retention rule; vLLM exposes it as a config knob, SGLang often reads it
from the model config.

## 11. Configuration / Compatibility

- vLLM: `--media-io-kwargs '{"video":{"num_frames":40}}'`,
  `--video-pruning-rate` (None), `--video-pruning-method` (`evs`),
  `--mm-ipc-gpu-memory-gb` (0), `VLLM_VIDEO_LOADER_BACKEND` (`opencv`),
  `VLLM_VIDEO_FETCH_TIMEOUT` (30), `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`
  (715,827,880); per-prompt `limit_per_prompt` supports video count/frames/size.
  `vllm/config/multimodal.py:333-356,370,464-500` `vllm/envs.py:72-90`
- SGLang: `VIDEO_MAX_PIXELS` env at import, `--mm-process-config` key
  `video_preprocessing_device`, `--limit-mm-data-per-request`,
  `--mm-io-worker-num`, `--media-url-max-file-size-mb` (64), `--media-url-timeout`.
  `python/sglang/srt/multimodal/qwen_vl_media_processing.py:21-23`
  `python/sglang/srt/arg_groups/fields/mm.py:74-100,122-133,160-166`
- Compatibility: GPU decode requires a codec backend (torchcodec/NVDEC); the
  retention mask must match the model's merge size and positional scheme.

## 12. Failure Modes / Diagnostics

- Decode dominates TTFT: the codec is not seeking, or `num_frames` is -1; check the loader backend and duration cap.
- OOM from frames: per-frame pixel cap or `max_duration` is too high; lower
  `VIDEO_MAX_PIXELS` / `VLLM_MAX_IMAGE_PIXELS`.
- Prompt/embedding length mismatch after pruning: the placeholder rewrite and
  the mask disagree; this is why SGLang sizes placeholders before the ViT.
- Accuracy drop after enabling pruning: `q` is too high; compare Video-MME at several `q` values before shipping.

## 13. Performance Evidence

- SGLang, 1x H100 95 GiB, `nvidia/Nemotron-Nano-12B-v2-VL-BF16`, batch 1, 30
  Video-MME videos, online TTFT (s, stderr ±0.38) and accuracy: EVS off q=0.0
  11.96 s / 0.665-0.668; q=0.4 9.97 s / 0.83 relative; q=0.7 8.79 s; q=0.9
  8.39 s / 0.644. Command uses `--chunked-prefill-size 8192
  --mem-fraction-static 0.8`. `python/sglang/srt/multimodal/evs/README.md:32-42`
- vLLM: no numeric video benchmark stored in-repo; the design doc points to an
  external A100 PR. 待验证. `docs/design/cuda_graphs_multimodal.md:332`

## 14. Related Mechanisms

- uses: `vision-serving.md` for the tower and cache, `audio-serving.md` when the container carries audio.
- extends: `mechanisms/kv-cache-state/prefix-cache.md` with video identity.
- related: `multimodal-runtime.md` (EPD), `mechanisms/disaggregation/epd.md`.
- measured_by: `mechanisms/observability/end-to-end-metrics.md`.

## 15. Sources

- vLLM: `vllm/multimodal/{video.py,processing/processor.py,config/multimodal.py}`,
  `vllm/multimodal/video_decoders/{base,torchcodec}.py`, `vllm/multimodal/video_prune/{evs,vidcom2}.py`,
  `vllm/model_executor/models/qwen3_vl.py`.
- SGLang: `python/sglang/srt/multimodal/{qwen_vl_media_processing.py,media_io.py,audio_from_video.py}`,
  `python/sglang/srt/multimodal/evs/{evs_module,evs_core,evs_processor}.py`, `.../evs/README.md`,
  `python/sglang/srt/managers/mm_schedule.py`, `python/sglang/srt/utils/video_decoder.py`,
  `python/sglang/srt/disaggregation/encoder/preprocessor.py`.
- Commits are linked inline in sections 8 and 9.
