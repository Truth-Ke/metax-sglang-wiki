---
id: mechanism.multimodal.vision
type: mechanism
domain: multimodal
family: vision
title: Vision Serving
aliases: [image serving, VLM vision encoder, image tiling]
frameworks: [vllm, sglang]
phases: [prefill, frontend]
bottlenecks: [compute, hbm-bandwidth, hbm-capacity, cache-miss]
scope: [operator, layer, gpu, engine]
model_patterns: [multimodal]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An image request turns one prompt into hundreds or thousands of visual tokens.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Vision Serving

## 1. Problem

An image request turns one prompt into hundreds or thousands of visual tokens.
The operator sees TTFT dominated by the vision encoder rather than the LLM,
GPU memory spikes when a 4K image is decoded at full resolution, and repeated
images in a conversation re-encode every turn. Vision serving removes that cost
by bounding pixels, merging patches into fewer tokens, batching encoder work
across requests, and caching encoder outputs and KV keyed by image identity.

## 2. First Principles

A ViT with patch size `p`, merge size `m`, and image `H x W` produces
`N = H*W/(p^2*m^2)` visual tokens. Encoder compute scales roughly
`O(N^2 * d)` for self-attention, so halving resolution quarters token count and
attention work. The LLM prefill then pays `N` positions of KV; at long context
the visual tokens compete with text for KV capacity. The crossover for tiling
is: a larger image adds `delta_N` tokens to the encoder and KV but may improve
accuracy; serve it only while `delta_N` fits the per-request token budget and
the encoder batch's remaining compute budget.

## 3. Mechanism

Decode only the image header first, enforce a pixel cap, then resize or tile to
model-specific grids. Convert the grid to patch tensors plus a placeholder span
in the prompt. Batch encoder items by modality and shape, reusing a captured
graph when the batch fits. Store the encoder output under a content hash so a
repeated image skips the tower; store the resulting KV under a prefix-cache key
that includes the image identity and offset, so text that follows the image can
reuse it. The invariant: an image is content-addressed before it costs GPU time.

## 4. Algorithm / Dataflow

1. Fetch bytes (network or local); validate size and content type.
2. Read image dimensions from the header; reject if `w*h` exceeds the cap.
3. Decode pixels; normalize color/layout; optionally use a GPU decoder.
4. Resize or tile to the model's expected grid; compute `grid_thw`.
5. Patchify to `pixel_values`; emit placeholder tokens for `N` embeddings.
6. Look up the encoder-output cache by item hash; miss -> batch with other
   misses and run the vision tower (graph replay or eager).
7. Scatter embeddings into the prompt at placeholder positions.
8. Prefill the LLM; the KV blocks carry image identity in their hash so later turns reuse them.

Steps 1-5 are CPU/IO and can overlap with GPU work; step 6 is the GPU
synchronization point.

## 5. Data Structures / Tensor Layout

- `pixel_values`: `[num_patches, C*temporal*p*p]`; `grid_thw`: `[num_tiles, 3]` with `(t, h, w)` in patch units.
  `vllm/model_executor/models/qwen2_vl.py:447-497`
- Placeholder span: `PlaceholderRange(offset, length, is_embed)`, mapping prompt positions to encoder-output rows.
  `vllm/multimodal/inputs.py:122-180`
- Encoder cache: `dict[mm_hash, torch.Tensor]` plus per-request feature specs.
  `vllm/v1/worker/gpu/mm/encoder_cache.py:10-53`
- SGLang static cache: byte-bounded `OrderedDict` LRU of `EmbeddingResult`, keyed by the ordered tuple of item hashes.
  `python/sglang/srt/mem_cache/multimodal_cache.py:76-160`

## 6. Cost Model

- Compute: encoder `O(N^2 d)` plus projection; LLM prefill `O(N * d^2)`.
- Memory: pixels `H*W*C` bytes during decode; embeddings `N*d`; KV `N` tokens.
- Communication: image bytes over the network; embeddings over PCIe/NVLink if the encoder is disaggregated.
- When it helps: repeated images, high-resolution inputs, and batches with
  several images; when it does not: unique small images where the tower is a
  small fraction of prefill, or a pixel cap already binding.

## 7. When It Helps / When It Does Not

- Helps when the same image or document page appears across turns, when many
  images share a request, and when the encoder can run as one large batch.
- Does not help when images are tiny and unique, or when the model's merge already reduces tokens to a few dozen.
- Tiling helps OCR and charts but hurts latency and KV; cap tiles per request.

## 8. vLLM Implementation

- `ImageMediaIO.load_bytes` opens only the header, checks `w*h` against
  `VLLM_MAX_IMAGE_PIXELS` before decoding, charges `w*h*4` to a decode budget,
  then decodes with PIL by default or with the faster opt-in torchcodec backend
  (`--media-io-kwargs '{"image": {"image_backend": "torchcodec"}}'`, falling
  back to PIL when unsupported).
  `vllm/multimodal/media/image.py:38,64-73,122-150`
  `docs/features/multimodal_inputs.md:1164-1188`
- Qwen2-VL patch embedding reshapes to `(L, C, temporal_patch_size, patch_size, patch_size)`; the merger sets
  `hidden_size = context_dim * spatial_merge_size^2` (default merge 2), so the
  token count is `prod(grid_thw) / merge^2`. `vllm/model_executor/models/qwen2_vl.py:447-497,547-558`
- The encoder runner stable-sorts items by modality, groups compatible items,
  replays a captured encoder graph when the batch fits, else runs
  `embed_multimodal` eagerly once per group, and restores input order.
  [702ce313f4](https://github.com/vllm-project/vllm/commit/702ce313f4f85f5f2e76b7796aa5cdc80f3595a1)
  `vllm/v1/worker/gpu/mm/encoder_runner.py:185-210`
- `group_and_batch_mm_kwargs` co-batches only items with matching key sets,
  field types, and shared-field values; grouping is consecutive by modality. `vllm/multimodal/utils.py:184-343`
- `MultiModalBudget` derives per-item max tokens, an encoder compute budget, and
  a cache size; `max_items_per_batch` is bounded by budget, tokens per item, and
  `max_num_reqs * max_items_per_prompt`. `vllm/multimodal/encoder_budget.py:44-193`
  `--encoder-cache-size` overrides the cache budget when set
  [261042baa6](https://github.com/vllm-project/vllm/commit/261042baa696a1412816508e6189587606bc64a7).
- The scheduler admits encoder inputs per step against the compute budget and
  resident cache, truncating the step at an item boundary when the item does
  not fit
  [bbd3e86926](https://github.com/vllm-project/vllm/commit/bbd3e86926f15e59e4c62246b4b3185e71fe7ff2).
  With `--disable-chunked-mm-input`, an oversized item is not split: the
  scheduler rolls the step back to before the item (or schedules nothing) and
  defers it until it fits whole
  [8e5314a468](https://github.com/vllm-project/vllm/commit/8e5314a46859cdd089a71c0e27ce6dd5fe05b17f).
  `vllm/v1/core/sched/scheduler.py:2158-2371`, `:2248-2269`
- Encoder outputs live in `EncoderCache` keyed by `mm_hash`; `gather_mm_embeddings`
  splices rows into `inputs_embeds` by placeholder range and raises on a cache miss except for drafter look-ahead.
  `vllm/v1/worker/gpu/mm/encoder_cache.py:10-53` `vllm/v1/worker/gpu/mm/encoder_runner.py:242-335`
- Encoder CUDA graphs capture per token budget (quarter-octave to 1024, step
  128 to 2560, then 1/8-octave; default max 5120), share buffers largest-first,
  and shard items across TP ranks when `--mm-encoder-tp-mode data`.
  [325bc507bc](https://github.com/vllm-project/vllm/commit/325bc507bcdb8ed92eced871e506025d40f2de6a)
  `vllm/v1/worker/encoder_cudagraph.py:77-219,253,732-861`
- The multimodal processor cache is `--mm-processor-cache-gb` 4 GiB per process,
  type `lru` or `shm`, hasher `blake3`, per-object shm cap 128 MiB; a miss on a
  data-less requeue raises `MultiModalCacheMissError` with the drifted hashes.
  `vllm/config/multimodal.py:388-410` `vllm/multimodal/cache/base.py:33-53`
- Visual prefix identity enters the KV hash as `("mm", identifier, offset)` for
  every block intersecting an image, so identical text after different images
  cannot share KV. `vllm/v1/core/kv_cache_utils.py:599-627,694-715`

## 9. SGLang Implementation

- Qwen-family `smart_resize` uses `IMAGE_FACTOR=28`, min `4*28*28`, max
  `SGLANG_IMAGE_MAX_PIXELS` (default `16384*28*28`), rejects extreme aspect
  ratios, rounds to the factor, then sqrt-clamps area into the pixel range.
  `python/sglang/srt/multimodal/qwen_vl_media_processing.py:17-27,57-89`
- InternVL `dynamic_preprocess` splits into 448-px tiles over the best
  aspect-ratio grid, `IMAGE_MAX_NUM=12` by default, optional thumbnail, stacking
  tiles to BF16; video calls it per frame. `python/sglang/srt/multimodal/processors/internvl.py:33,143-205`
- Qwen-VL placeholder count is `prod(grid_thw) // spatial_merge_size^2`, read from the HF vision config.
  `python/sglang/srt/multimodal/processors/qwen_vl.py:265,286-326`
- Cross-request encoder batching: `_batch_encode_per_image_misses` collects
  misses from all per-image requests in a chunk, dedups by
  `(cache_key, token_count)`, calls the embedder once for the union, splits
  outputs, and stores them in the embedding cache.
  [9306278fbc](https://github.com/sgl-project/sglang/commit/9306278fbc988bf29c88a142816d3a5a4ad4f4e2)
  `python/sglang/srt/managers/mm_schedule.py:394-488`
- The chunked-prefill path classifies per-image (single span or audio) versus
  full/EVS (multi-span video) requests, batches per-image misses, then assembles
  chunks in request order; HIP/XPU keeps the per-request path. `python/sglang/srt/managers/mm_schedule.py:598-709`
- `MultiModalStaticCache` is byte-bounded LRU keyed by `combine_hashes` of item
  hashes; it refuses an item larger than `max_size` and clones sliced storage so
  one entry cannot pin a batched buffer. Default budget is `SGLANG_VLM_CACHE_SIZE_MB=100`.
  [f5b3ccd9a5](https://github.com/sgl-project/sglang/commit/f5b3ccd9a549c3cc5237a7bc7b9f6b659f6c1fcd)
  `python/sglang/srt/mem_cache/multimodal_cache.py:76-160` `python/sglang/srt/environ.py:2034`
- Multimodal placeholder token ids are filled with per-item hashes before
  radix matching, then clamped to the vocab after embeddings are gathered; this
  is how the radix cache distinguishes images. `python/sglang/srt/managers/mm_utils.py:494-498`
- `ViTCudaGraphRunner` introduced the ViT graph
  [3b8a824b8b](https://github.com/sgl-project/sglang/commit/3b8a824b8b2ed140e0ed97f7227eda2349818576);
  the current `(x_3d.shape[0], attention_layout_key)` key and retired
  rotary workspace come from
  [e6a6492057](https://github.com/sgl-project/sglang/commit/e6a64920572a5d93f7480c68bd78120c94f73ab0).
  Deepstack and DP-capture behavior are in the same file.
  `python/sglang/srt/multimodal/vit_cuda_graph_runner.py:30-171`
- A content-addressed preprocessing cache (`MultimodalPreprocessCache`) is a
  thread-safe CPU LRU with async single-flight and a generation counter; keys
  include content digest, modality, processor fingerprint, and kwargs.
  [e8c7dddfa0](https://github.com/sgl-project/sglang/commit/e8c7dddfa0114479eec10514e89bea016652c43e)
  `python/sglang/srt/multimodal/cache/preprocess_cache.py:121-250`

## 10. Comparison

vLLM binds vision work to the scheduler: encoder budget and cache are
scheduler-owned, encoder graphs are captured per token budget, and the frontend
holds a processor cache. SGLang batches across requests inside the multimodal
scheduler and keeps a separate embedding cache plus a ViT graph runner; its
preprocessing cache is content-addressed before the tower. vLLM's KV hash
includes image identity with an offset; SGLang encodes identity into
placeholder token ids and radix keys.

## 11. Configuration / Compatibility

- vLLM: `--mm-processor-cache-gb` (4), `--mm-processor-cache-type` (`lru`),
  `--mm-hasher-algorithm` (`blake3`), `--mm-encoder-tp-mode` (`weights`),
  `--encoder-cache-size`, `--disable-chunked-mm-input`; encoder graphs use
  `--compilation-config '{"cudagraph_mm_encoder": true,
  "encoder_cudagraph_token_budgets": [...]}'`, `VLLM_MAX_IMAGE_PIXELS`
  (178,956,970). `vllm/config/multimodal.py:388-436`
  `vllm/config/scheduler.py:183-208`
  `vllm/config/compilation.py:659-688`
- SGLang: `--mm-attention-backend`, `--image-processor-backend`
  (`auto` default; `torchvision` forces the fast backend; `pil` disables the
  fast processor and is the compatibility fallback), `--limit-mm-data-per-request`,
  `--mm-process-config`, `--enable-prefix-mm-cache`, `--mm-enable-dp-encoder`;
  `SGLANG_VLM_CACHE_SIZE_MB=100`, `SGLANG_IMAGE_MAX_PIXELS`, `SGLANG_VIT_ENABLE_CUDA_GRAPH=False`.
  `python/sglang/srt/arg_groups/fields/mm.py:37-88,160-177`
  `python/sglang/srt/hf_transformers/processor.py:59-84`
  `python/sglang/srt/multimodal/multimodal_processor_mixin.py:61-62`
  `python/sglang/srt/environ.py:2034-2042`
- Compatibility: the encoder attention backend is model-specific
  (`sdpa/fa3/fa4/triton_attn/...` in SGLang; FA2/FA3/FLASHINFER in vLLM), and a
  graph capture only works for supported towers. `docs/design/cuda_graphs_multimodal.md:20-53`

## 12. Failure Modes / Diagnostics

- OOM during image decode: the pixel cap is above GPU memory or decode runs on
  the engine; lower `VLLM_MAX_IMAGE_PIXELS` / `SGLANG_IMAGE_MAX_PIXELS`.
- Encoder cache miss at gather time: the item was evicted between schedule and
  forward, or hashes drifted; check cache size and requeue behavior.
- Repeated images re-encode every turn: the cache key includes processor
  version/kwargs, or the prefix hash lacks the image identity.
- Vision tokens crowd out text KV: lower tiles or enable patch merge; watch `N` per request against the KV budget.

## 13. Performance Evidence

- vLLM, 1x GB200, Qwen3-VL-30B-A3B-Instruct, 3000 VisionArena-Chat prompts,
  `max_model_len=32768`, dtype not recorded in the doc, mean/P99 encoder
  latency: encoder CUDA graphs
  give FLASH_ATTN +11.8% mean (5.13->4.52 ms) and +31.6% P99 (9.16->6.26 ms);
  FLASHINFER +19.6% mean (5.42->4.36 ms) and +40.3% P99 (10.87->6.49 ms).
  `docs/design/cuda_graphs_multimodal.md:283-315`
- vLLM, 4x GB200 TP=4 DP=4, `--mm-encoder-tp-mode data`, Qwen3-VL-32B-Instruct,
  1000 random-mm prompts, 20 images/request at 336x336, `max_model_len=8192`:
  FLASH_ATTN +18.4% mean (28.39->23.16 ms), +14.0% P99 (238.78->205.28 ms);
  FLASHINFER +44.4% mean (23.24->12.91 ms), +84.9% P99 (172.41->26.05 ms).
  `docs/design/cuda_graphs_multimodal.md:299-315`
- SGLang: no measured ViT-graph or tiling numbers found in-repo; 待验证.
  Searched `SGLANG_VIT_ENABLE_CUDA_GRAPH`, `speedup`, `benchmark`.

## 14. Related Mechanisms

- uses: `mechanisms/request-frontend/multimodal-preprocess.md`.
- extends: `mechanisms/kv-cache-state/prefix-cache.md` with image identity.
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`.
- related: `video-serving.md`, `multimodal-runtime.md`, `vision-serving.md`.

## 15. Sources

- vLLM: `vllm/multimodal/{media/image.py,utils.py,encoder_budget.py,inputs.py,cache/base.py}`,
  `vllm/v1/worker/gpu/mm/{encoder_runner,encoder_cache}.py`, `vllm/v1/worker/encoder_cudagraph.py`,
  `vllm/v1/core/{sched/scheduler.py,kv_cache_utils.py}`, `vllm/model_executor/models/qwen2_vl.py`,
  `docs/design/cuda_graphs_multimodal.md`.
- SGLang: `python/sglang/srt/multimodal/{qwen_vl_media_processing.py,processors/internvl.py,processors/qwen_vl.py,vit_cuda_graph_runner.py,cache/preprocess_cache.py}`,
  `python/sglang/srt/managers/{mm_schedule.py,mm_utils.py}`, `python/sglang/srt/mem_cache/multimodal_cache.py`.
- Commits are linked inline in sections 8 and 9.
