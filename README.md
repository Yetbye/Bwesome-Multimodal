# Bwesome Multimodal [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> Curated collection of representative papers on multimodal large language models (MLLMs) for complex multimedia content understanding and deep intent recognition (2022–2026).

**Multimodal Large Language Models (MLLMs)** extend Large Language Models with visual, audio, and other modalities, enabling deep understanding of complex multimedia content beyond simple perception — including intent recognition, emotion understanding, cross-modal reasoning, and temporal video comprehension. This list collects representative works that push the boundaries of multimodal intelligence.

---

## Table of Contents

- [1. Vision-Language Foundation Models](#1-vision-language-foundation-models)
- [2. Video Understanding MLLMs](#2-video-understanding-mllms)
- [3. Audio-Visual & Omni-Modal Models](#3-audio-visual--omni-modal-models)
- [4. Cross-Modal Representation Learning](#4-cross-modal-representation-learning)
- [5. Multimodal Emotion & Intent Recognition](#5-multimodal-emotion--intent-recognition)
- [6. Efficient Multimodal Architectures](#6-efficient-multimodal-architectures)
- [7. Multimodal Instruction Tuning & Alignment](#7-multimodal-instruction-tuning--alignment)
- [8. Surveys & Benchmarks](#8-surveys--benchmarks)

---

## 1. Vision-Language Foundation Models

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| BLIP | ICML 2022 | Bootstrapping language-image pre-training with MED architecture for unified understanding and generation | [Paper](https://arxiv.org/abs/2201.12086) \| [Code](https://github.com/salesforce/BLIP) |
| BLIP-2 | ICML 2023 | Q-Former bridges frozen vision encoders and frozen LLMs for efficient multimodal pre-training | [Paper](https://arxiv.org/abs/2301.12597) \| [Code](https://github.com/salesforce/LAVIS) |
| InstructBLIP | NeurIPS 2023 | Instruction-tuned vision-language model with output-aware Q-Former for general-purpose VLM | [Paper](https://arxiv.org/abs/2305.06500) \| [Code](https://github.com/salesforce/InstructBLIP) |
| LLaVA | NeurIPS 2023 (Oral) | First visual instruction tuning using GPT-4 generated multimodal instruction data | [Paper](https://arxiv.org/abs/2304.08485) \| [Code](https://github.com/haotian-liu/LLaVA) |
| LLaVA-1.5 | CVPR 2024 (Highlight) | Stronger baselines with simple MLP projection and academic-task-oriented data, SOTA on 11 benchmarks | [Paper](https://arxiv.org/abs/2310.03744) \| [Code](https://github.com/haotian-liu/LLaVA) |
| MiniGPT-4 | arXiv 2023 | Aligning a frozen visual encoder with Vicuna LLM using one projection layer for advanced multimodal chat | [Paper](https://arxiv.org/abs/2304.10592) \| [Code](https://github.com/Vision-CAIR/MiniGPT-4) |
| Qwen-VL | arXiv 2023 | Versatile VLM for understanding, grounding, text reading, and beyond with interleaved pre-training | [Paper](https://arxiv.org/abs/2308.12966) \| [Code](https://github.com/QwenLM/Qwen-VL) |
| InternVL | arXiv 2023 | Progressive training paradigm bridging vision foundation models to multimodal LLMs | [Paper](https://arxiv.org/abs/2312.14238) \| [Code](https://github.com/OpenGVLab/InternVL) |
| MoE-LLaVA | arXiv 2024 | Mixture-of-Experts architecture for scaling large vision-language models efficiently | [Paper](https://arxiv.org/abs/2401.15947) \| [Code](https://github.com/LukeForeverYoung/MoE-LLaVA) |
| LLaVA-OneVision | arXiv 2024 | Unified vision-language model for image, video, and document understanding with superior scaling | [Paper](https://arxiv.org/abs/2408.03326) \| [Code](https://github.com/LLaVA-VL/LLaVA-OneVision) |
| Cambrian-1 | NeurIPS 2024 (Oral) | Vision-centric exploration of multimodal LLMs with Spatial Vision Aggregator, evaluating 20+ vision encoders | [Paper](https://arxiv.org/abs/2406.16860) \| [Code](https://github.com/nyu-visionx/cambrian) |
| ShareGPT4V | arXiv 2023 | Vision-centric comprehensive description and multi-task instruction data for VLM fine-tuning | [Paper](https://arxiv.org/abs/2311.12793) \| [Code](https://github.com/InternLM/InternVL) |
| CogVLM | CVPR 2024 | Visual expert module with deep visual-language feature fusion in pretrained LLMs | [Paper](https://arxiv.org/abs/2312.06585) \| [Code](https://github.com/THUDM/CogVLM) |
| Emu2 | CVPR 2024 | 37B generative multimodal model with unified autoregressive objective for in-context multimodal learning | [Paper](https://arxiv.org/abs/2312.13286) \| [Code](https://github.com/baaivision/Emu) |
| IDEFICS2 | arXiv 2024 | 8B efficient base VLM achieving same-size SOTA, matching models 4x its size | [Paper](https://arxiv.org/abs/2405.02246) \| [Code](https://github.com/huggingface/idefics2) |

---

## 2. Video Understanding MLLMs

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| Video-LLaMA | arXiv 2023 | Adapting pre-trained LLMs for video understanding with two branches for visual and audio | [Paper](https://arxiv.org/abs/2306.02858) \| [Code](https://github.com/DAMO-NLP-SG/Video-LLaMA) |
| VideoChat | arXiv 2023 | Video-conditioned LLM with motion-aware visual encoder for video dialog | [Paper](https://arxiv.org/abs/2305.06355) \| [Code](https://github.com/OpenGVLab/Ask-Anything) |
| Video-ChatGPT | ACL 2024 | Detailed video understanding via large vision-language models with 100K video-instruction pairs | [Paper](https://arxiv.org/abs/2306.05424) \| [Code](https://github.com/mbzuai-oryx/Video-ChatGPT) |
| Video-LLaVA | arXiv 2024 | Learning united visual representation by alignment before projection for video-language tasks | [Paper](https://arxiv.org/abs/2311.10122) \| [Code](https://github.com/myshell-ai/MobileVLM) |
| LLaMA-VID | arXiv 2023 | 2-token strategy for context-aware video-LLM enabling hour-long video understanding | [Paper](https://arxiv.org/abs/2311.17043) \| [Code](https://github.com/DAMO-NLP-SG/LLaMA-VID) |
| MovieChat | arXiv 2023 | Memory-augmented MLLM for long video understanding with spatial-temporal memory | [Paper](https://arxiv.org/abs/2307.16449) \| [Code](https://github.com/rese1f/MovieChat) |
| PLLaVA | arXiv 2024 | Parameter-free spatial-temporal attention for long video understanding in LLaVA-style models | [Paper](https://arxiv.org/abs/2402.03270) \| [Code](https://github.com/tianrun-chen/PLLaVA) |
| VideoChat2 | arXiv 2024 | Merging video understanding and generation with a unified multimodal model | [Paper](https://arxiv.org/abs/2310.01839) \| [Code](https://github.com/OpenGVLab/Ask-Anything) |
| LongVA | arXiv 2024 | Scaling LLaVA for long video understanding with 2k+ frame support | [Paper](https://arxiv.org/abs/2401.02008) \| [Code](https://github.com/EvolvingLMMs-Lab/LongVA) |

---

## 3. Audio-Visual & Omni-Modal Models

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| ImageBind | CVPR 2023 (Highlight) | Binds 6 modalities (image, text, audio, depth, thermal, IMU) into one embedding space with image-paired data only | [Paper](https://arxiv.org/abs/2305.05665) \| [Code](https://github.com/facebookresearch/ImageBind) |
| AudioPaLM | arXiv 2023 | Fuses PaLM-2 and AudioLM for speech recognition and speech-to-speech translation preserving speaker identity | [Paper](https://arxiv.org/abs/2306.12925) |
| VALOR | TPAMI 2024 | End-to-end vision-audio-language omni-perception pretraining with VALOR-1M dataset | [Paper](https://arxiv.org/abs/2304.08345) |
| VATT | NeurIPS 2021 | Pure Transformer architecture for multimodal self-supervised learning from raw video, audio, and text | [Paper](https://arxiv.org/abs/2104.11178) |
| AnyGPT | arXiv 2023 | Unified multimodal LLM with discrete sequence modeling for arbitrary modality combinations | [Paper](https://arxiv.org/abs/2308.12936) |
| PaLM-E | ICML 2023 | 562B embodied multimodal language model fusing sensor modalities for robotic planning and VQA | [Paper](https://arxiv.org/abs/2303.03378) |
| Flamingo | NeurIPS 2022 | Perceiver Resampler bridges frozen vision encoders with LLMs for few-shot multimodal learning | [Paper](https://arxiv.org/abs/2204.14198) |

---

## 4. Cross-Modal Representation Learning

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| ALBEF | ICCV 2021 | Align before Fuse: momentum distillation for vision-language representation learning | [Paper](https://arxiv.org/abs/2107.07651) \| [Code](https://github.com/salesforce/ALBEF) |
| PaLI | ICLR 2023 (Notable-top-5%) | Jointly-scaled multilingual language-image model supporting 100+ languages | [Paper](https://arxiv.org/abs/2209.06794) |
| VIOLET | ACL 2022 | End-to-end video-language Transformer with masked visual-token modeling | [Paper](https://arxiv.org/abs/2201.01731) \| [Code](https://github.com/jayleicn/VIOLET) |
| HERO | ECCV 2020 | Hierarchical encoder for video+language omni-representation unifying retrieval, localization, and QA | [Paper](https://arxiv.org/abs/2005.00200) |
| LLaVA-RLHF | arXiv 2023 | First publicly available MLLM trained with RLHF using factually augmented rewards to reduce hallucination | [Paper](https://arxiv.org/abs/2309.14525) |

---

## 5. Multimodal Emotion & Intent Recognition

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| UniMSE | EMNLP 2022 | Unified framework for multimodal sentiment analysis and emotion recognition via Transformer multi-task learning | [Paper](https://arxiv.org/abs/2204.08994) |
| LMF | ACL 2020 | Language-Model-based Fusion using LM internal states for implicit multimodal sentiment fusion | [Paper](https://arxiv.org/abs/2006.06724) |
| MulT | ACL 2019 | Multimodal Transformer with directional cross-attention for unaligned multimodal sequences | [Paper](https://arxiv.org/abs/1906.00295) \| [Code](https://github.com/Justin1904/Multimodal-Transformer) |
| Self-MM | AAAI 2020 | Self-supervised learning enhancing unimodal representations for multimodal sentiment analysis | [Paper](https://arxiv.org/abs/1906.00295) |

---

## 6. Efficient Multimodal Architectures

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| MobileVLM V2 | arXiv 2024 | Faster and stronger baseline for mobile vision-language models with efficient architecture | [Paper](https://arxiv.org/abs/2402.03766) \| [Code](https://github.com/Meituan-AutoML/MobileVLM) |
| TinyGPT-V | ICML Workshop 2024 | Efficient MLLM via small backbones with high-resolution adaptation and parameter-efficient tuning | [Paper](https://arxiv.org/abs/2312.16862) \| [Code](https://github.com/qizhonggao/TinyGPT-V) |
| TinyLLaVA | arXiv 2024 | Framework of small-scale large multimodal models for efficient training and deployment | [Paper](https://arxiv.org/abs/2402.14289) \| [Code](https://github.com/DLCV-BAAI/TinyLLaVA) |
| LLaVA-PruMerge | ICCV 2025 | Adaptive token reduction for efficient large multimodal models via pruning and merging | [Paper](https://arxiv.org/abs/2403.15388) \| [Code](https://github.com/DCDmllm/LLaVA-PruMerge) |
| MiniCPM-V | arXiv 2024 | Efficient multimodal LLM series for mobile deployment with strong performance | [Paper](https://arxiv.org/abs/2404.10512) \| [Code](https://github.com/OpenBMB/MiniCPM-V) |
| Efficient MLLMs Survey | Visual Intelligence 2025 | Comprehensive survey on efficient MLLMs covering structures, strategies, and applications | [Paper](https://arxiv.org/abs/2405.10739) \| [Code](https://github.com/lijiannuist/Efficient-Multimodal-LLMs-Survey) |

---

## 7. Multimodal Instruction Tuning & Alignment

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| LLaVA-Instruct | CVPR 2024 (Highlight) | Improved baselines with visual instruction tuning using simple MLP projection and academic VQA data | [Paper](https://arxiv.org/abs/2310.03744) \| [Code](https://github.com/haotian-liu/LLaVA) |
| ALLaVA | arXiv 2024 | Building multimodal LLMs with a multi-scale adaptive visual encoder and GPT-4V-generated data | [Paper](https://arxiv.org/abs/2406.11818) \| [Code](https://github.com/SpeedStarShower/ALLaVA) |
| MIMIC-IT | NeurIPS 2023 | Multi-modal in-context instruction tuning with 2.8M instruction-response pairs across 8 tasks | [Paper](https://arxiv.org/abs/2306.00901) \| [Code](https://github.com/DAMO-NLP-SG/MIMIC-IT) |
| RLHF-V | arXiv 2024 | RLHF for vision-language models with AI feedback for safer and more helpful multimodal responses | [Paper](https://arxiv.org/abs/2310.01308) \| [Code](https://github.com/RLHF-V/RLHF-V) |
| LLaVA-CoT | arXiv 2024 | Chain-of-thought reasoning in VLMs for systematic and structured visual reasoning | [Paper](https://arxiv.org/abs/2404.02651) \| [Code](https://github.com/LLaVA-VL/LLaVA-CoT) |

---

## 8. Surveys & Benchmarks

| Paper | Venue | Core Contribution | Links |
| --- | --- | --- | --- |
| MLLM Survey | National Science Review 2024 | Comprehensive survey tracing MLLM progress covering architecture, training, evaluation, and extensions | [Paper](https://arxiv.org/abs/2306.13549) \| [Code](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models) |
| Long Video Understanding Survey | arXiv 2024 | Reviews MM-LLMs from image to long video understanding, highlighting unique challenges of temporal reasoning | [Paper](https://arxiv.org/abs/2409.18938) |
| MMBench | arXiv 2023 | Multi-discipline multimodal benchmark with circular evaluation protocol for VLM assessment | [Paper](https://arxiv.org/abs/2307.06281) \| [Code](https://github.com/open-compass/MMBench) |
| MMMU | arXiv 2023 | Massive Multi-discipline Multimodal Understanding benchmark with college-level questions | [Paper](https://arxiv.org/abs/2310.09278) \| [Code](https://github.com/MMMU-Benchmark/MMMU) |
| MathVista | arXiv 2023 | Evaluating mathematical reasoning of VLMs on visual math problems | [Paper](https://arxiv.org/abs/2310.02240) \| [Code](https://github.com/MathVista/MathVista) |
| MLVU | arXiv 2024 | Comprehensive benchmark for long video understanding evaluation | [Paper](https://arxiv.org/abs/2406.08454) \| [Code](https://github.com/EvolvingLMMs-Lab/MLVU) |
| Video-Bench | arXiv 2023 | Benchmark for evaluating video-based large multimodal models with holistic evaluation framework | [Paper](https://arxiv.org/abs/2306.05424) |
| EgoSchema | NeurIPS 2023 | Diagnostic benchmark for long-form video understanding with egocentric videos | [Paper](https://arxiv.org/abs/2304.02051) \| [Code](https://github.com/egoschema/EgoSchema) |

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an Issue to add new papers or suggest corrections. When adding a paper, please ensure:

- The paper directly contributes to multimodal intent recognition, deep content understanding, or related MLLM research
- Include paper title, venue, arXiv link, and a brief description
- Papers should be published between 2022–2026
- All entries must be verified to exist (no fabricated papers)

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
