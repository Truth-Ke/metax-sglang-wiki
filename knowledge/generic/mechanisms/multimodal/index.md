# 通用知识 / Mechanisms / multimodal

- [Audio Serving](audio-serving.md)：Audio arrives as compressed containers at arbitrary sample rates and channel counts, while a speech model expects one rate, mono, and a bounded clip length.
- [Multimodal Runtime](multimodal-runtime.md)：A multimodal model has three stages with different scaling laws: media preprocessing (CPU/IO), the encoder (GPU compute), and the language model (prefill/decode).
- [Video Serving](video-serving.md)：A video is thousands of frames and millions of pixels; naively encoding all of them explodes TTFT and KV capacity.
- [Vision Serving](vision-serving.md)：An image request turns one prompt into hundreds or thousands of visual tokens.
