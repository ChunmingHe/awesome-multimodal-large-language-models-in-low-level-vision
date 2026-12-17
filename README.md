# <p align=center>Awesome Multimodal Large Language Models In Low-level Vision[![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/ChunmingHe/awesome-multimodal-large-language-models-in-low-level-vision)</p>

<p align=center>🔥A curated list of awesome <b>Multimodal Large Language Models(MLLMs)</b> & <b>Vision-Language Models(VLMs)</b> in low-level vision.🔥</p>

<p align=center>Please feel free to offer your suggestions in the Issues and pull requests to add links.</p>

<p align=center><b>[ Last updated at 2026/12/17 ]</b></p>

## Contents

- [Awesome Multimodal Large Language Models In Low-level Vision](#awesome-multimodal-large-language-models-in-low-level-vision)
  - [Contents](#contents)
  - [Latest Works Recommended](#latest-works-recommended)
  - [Awesome Papers](#awesome-papers)
    - [1. Adapting VLMs for Low-Level Vision](#1-adapting-vlms-for-low-level-vision)
      - [1.1 Visual side](#11-visual-side)
        - [1.1.1 Resolution handling](#111-resolution-handling)
        - [1.1.2 Degradation-aware encoders](#112-degradation-aware-encoders)
      - [1.2 Language side](#12-language-side)
        - [1.2.1 Soft prompts](#121-soft-prompts)
        - [1.2.2 Instruction tuning](#122-instruction-tuning)
      - [1.3 Efficient tuning and alignment](#13-efficient-tuning-and-alignment)
        - [1.3.1 Adapters and low-rank updates](#131-adapters-and-low-rank-updates)
        - [1.3.2 Frozen backbone and trained interface](#132-frozen-backbone-and-trained-interface)
        - [1.3.3 Reward-based alignment](#133-reward-based-alignment)
    - [2. VLM as Auxiliary](#2-vlm-as-auxiliary)
      - [2.1 Semantic Provider](#21-semantic-provider)
        - [2.1.1 Caption and text conditioning](#211-caption-and-text-conditioning)
        - [2.1.2 Embedding and feature conditioning](#212-embedding-and-feature-conditioning)
        - [2.1.3 Region and subject awareness](#213-region-and-subject-awareness)
      - [2.2 Degradation Interpreter](#22-degradation-interpreter)
        - [2.2.1 Classification and embedding](#221-classification-and-embedding)
        - [2.2.2 Generated descriptions and scores](#222-generated-descriptions-and-scores)
        - [2.2.3 Task and degradation prompts](#223-task-and-degradation-prompts)
      - [2.3 Quality Evaluator](#23-quality-evaluator)
        - [2.3.1 Assessment models](#231-assessment-models)
        - [2.3.2 Training losses and data selection](#232-training-losses-and-data-selection)
        - [2.3.3 Rewards in training](#233-rewards-in-training)
        - [2.3.4 Selection and feedback at inference](#234-selection-and-feedback-at-inference)
      - [2.4 Intelligent Controller](#24-intelligent-controller)
        - [2.4.1 Tuned planners](#241-tuned-planners)
        - [2.4.2 Untuned planners](#242-untuned-planners)
        - [2.4.3 Interactive refinement](#243-interactive-refinement)
    - [3. VLM as Restorer](#3-vlm-as-restorer)
      - [3.1 Discrete tokens](#31-discrete-tokens)
        - [3.1.1 Sequential prediction](#311-sequential-prediction)
      - [3.2 Continuous features](#32-continuous-features)
        - [3.2.1 Sequential prediction](#321-sequential-prediction)
        - [3.2.2 Parallel prediction](#322-parallel-prediction)
        - [3.2.3 Iterative prediction](#323-iterative-prediction)
      - [3.3 Vector paths](#33-vector-paths)
        - [3.3.1 Sequential prediction](#331-sequential-prediction)
      - [3.4 Supporting techniques](#34-supporting-techniques)
        - [3.4.1 Tokenizers](#341-tokenizers)
    - [4. Task and Domain Perspectives](#4-task-and-domain-perspectives)
      - [4.1 Inpainting and completion](#41-inpainting-and-completion)
      - [4.2 Image fusion](#42-image-fusion)
      - [4.3 Medical imaging](#43-medical-imaging)
      - [4.4 Remote sensing, video and 3D data](#44-remote-sensing-video-and-3d-data)
  - [Datasets](#datasets)
    - [Datasets and data collection](#datasets-and-data-collection)
    - [Benchmarks and evaluation protocols](#benchmarks-and-evaluation-protocols)
    - [Evaluation metrics and perception](#evaluation-metrics-and-perception)
  - [Related Surveys Recommended](#related-surveys-recommended)
  - [Other Awesome VLM Papers](#others)
    - [Foundations and general-purpose models](#foundations-and-general-purpose-models)
    - [Restoration and vision baselines](#restoration-and-vision-baselines)
    - [Other related work](#other-related-work)

## <a id="latest-works-recommended">Latest Works Recommended</a>

**Reti-Diff: Illumination Degradation Image Restoration with Retinex-based Latent Diffusion Model**<br />*Chunming He, Chengyu Fang, Yulun Zhang, Kai Li, Longxiang Tang, Chenyu You, Fengyang Xiao, Zhenhua Guo, Xiu Li*<br />
ICLR 2025, Spotlight. [[Paper](https://iclr.cc/virtual/2025/poster/28550)] [[Github](https://github.com/ChunmingHe/Reti-Diff)]<br />
2023-11<br />

**Diffusion Models in Low-Level Vision: A Survey**<br />*Chunming He, Yuqi Shen, Chengyu Fang, Fengyang Xiao, Longxiang Tang, Yulun Zhang, Wangmeng Zuo, Zhenhua Guo, Xiu Li*<br />TPAMI. [[Paper](https://doi.org/10.1109/tpami.2025.3545047)]<br />2024-06

## <a id="awesome-papers">Awesome Papers</a>

### <a id="1-adapting-vlms-for-low-level-vision">1. Adapting VLMs for Low-Level Vision</a>

#### <a id="11-visual-side">1.1 Visual side</a>

##### <a id="111-resolution-handling">1.1.1 Resolution handling</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s1] <br> [**Exploring CLIP for Assessing the Look and Feel of Images**](https://doi.org/10.1609/aaai.v37i2.25353) <br> | AAAI | 2022-07 | [Github](https://github.com/IceClear/CLIP-IQA) |
| ![Star][s2] <br> [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/zwx8981/LIQE) |
| ![Star][s3] <br> [**LLaVA-NeXT: Improved reasoning, OCR, and world knowledge**](https://llava-vl.github.io/blog/2024-01-30-llava-next/) <br> | Blog | 2024-01 | [Github](https://github.com/haotian-liu/LLaVA) |
| ![Star][s4] <br> [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) <br> | arXiv | 2024-03 | [Github](https://github.com/miccunifi/QualiCLIP) |
| ![Star][s5] <br> [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://doi.org/10.1109/tip.2025.3639998) <br> | TIP | 2024-05 | [Github](https://github.com/XPixelGroup/DepictQA) |
| [**Dog-IQA: Standard-guided Zero-shot MLLM for Mix-grained Image Quality Assessment**](https://arxiv.org/abs/2410.02505) <br> | arXiv | 2024-10 | [Project](https://github.com/Kai-Liu001/Dog-IQA) |
| ![Star][s6] <br> [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) <br> | arXiv | 2024-10 | [Github](https://github.com/shallowdream204/LoRA-IR) |
| ![Star][s7] <br> [**Enhancing Ultrahigh Resolution Remote Sensing Imagery Analysis With ImageRAG: A new framework**](https://doi.org/10.1109/mgrs.2025.3574742) <br> | GRSM | 2024-11 | [Github](https://github.com/om-ai-lab/ImageRAG) |
| ![Star][s8] <br> [**Low-Light Image Enhancement via Generative Perceptual Priors**](https://doi.org/10.1609/aaai.v39i10.33168) <br> | AAAI | 2024-12 | [Github](https://github.com/LowLevelAI/GPP-LLIE) |
| ![Star](https://img.shields.io/github/stars/NVlabs/VILA.svg?style=social&label=Star) <br> [**NVILA: Efficient Frontier Visual Language Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_NVILA_Efficient_Frontier_Visual_Language_Models_CVPR_2025_paper.html) <br> | CVPR | 2024-12 | [Github](https://github.com/NVlabs/VILA) |
| ![Star][s9] <br> [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) <br> | ICLR | 2024-12 | [Github](https://github.com/mrluin/UniRestorer) |
| ![Star][s10] <br> [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://doi.org/10.1109/ISCAS56072.2025.11043366) <br> | ISCAS | 2025-02 | [Github](https://github.com/JunFu1995/CLIP-DQA) |
| ![Star](https://img.shields.io/github/stars/NVlabs/FeatSharp.svg?style=social&label=Star) <br> [**FeatSharp: Your Vision Model Features, Sharper**](https://icml.cc/virtual/2025/poster/44186) <br> | ICML | 2025-02 | [Github](https://github.com/NVlabs/FeatSharp) |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://doi.org/10.1109/tcsvt.2026.3657415) <br> | TCSVT | 2025-04 | - |
| ![Star][s11] <br> [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TianyuCodings/EdiVal) |
| ![Star][s12] <br> [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Github](https://github.com/Roveer/Patch-Based-Adapter) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) <br> | NeurIPS | 2026-01 | - |
| ![Star][s13] <br> [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://doi.org/10.1007/978-3-032-37026-6_34) <br> | ECCV | 2026-01 | [Github](https://github.com/EthanLiang99/Zoom-IQA) |
| [**Global-Local Dual Perception for MLLMs in High-Resolution Text-Rich Image Translation**](https://eccv.ecva.net/virtual/2026/poster/5236) <br> | ECCV | 2026-02 | [Project](https://github.com/JunxinLu001/GLoTran) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) <br> | AAAI | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| ![Star][s14] <br> [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://doi.org/10.1109/ICME66108.2026.11790760) <br> | ICME | 2026-06 | [Github](https://github.com/YMlinfeng/MST-CLIPIQA) |
| ![Star][s15] <br> [**Learning Where to Look and How to Judge: Resolution-agnostic Image Quality Assessment with Quality-aware Saliency**](https://openaccess.thecvf.com/content/CVPR2026/html/Gedik_Learning_Where_to_Look_and_How_to_Judge_Resolution-agnostic_Image_CVPR_2026_paper.html) <br> | CVPR | 2026-06 | [Github](https://github.com/hakan-emre-gedik/ReLIQS) |
| ![Star][s16] <br> [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) <br> | NeurIPS | 2026-06 | [Github](https://github.com/narthchin/Tool-IQA) |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) <br> | ICML | 2026-07 | - |
| ![Star][s17] <br> [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://doi.org/10.1016/j.isprsjprs.2026.07.028) <br> | ISPRS JPRS | 2026-07 | [Github](https://github.com/zzaiyan/CoRE-UIR) |
| ![Star][s18] <br> [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) <br> | arXiv | 2026-08 | [Github](https://github.com/jzhws/LLaVA-Assessor) |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://openreview.net/forum?id=U8oZPCQSm3) <br> | ECCV WS (LoViF) | 2026-08 | - |
| ![Star][s19] <br> [**HIFC-IQA: Train-Free Cross-Domain Image Quality Assessment via Dual-Process Cognition**](https://neurips.cc/virtual/2026/poster/149761) <br> | NeurIPS | 2026-11 | [Github](https://github.com/Hitly3015/HIFC-IQA) |
| [**ResVision: Spectrum-Matched Resizing and Context-Preserving Inspection for VLMs**](https://arxiv.org/abs/2611.26318) <br> | arXiv | 2026-11 | - |

##### <a id="112-degradation-aware-encoders">1.1.2 Degradation-aware encoders</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s2] <br> [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/zwx8981/LIQE) |
| ![Star][s20] <br> [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) <br> | ECCV | 2023-10 | [Github](https://github.com/jiangyitong/AutoDIR) |
| ![Star][s21] <br> [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) <br> | ICLR | 2023-10 | [Github](https://github.com/Algolzw/daclip-uir) |
| ![Star][s22] <br> [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/cswry/SeeSR) |
| ![Star][s4] <br> [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) <br> | arXiv | 2024-03 | [Github](https://github.com/miccunifi/QualiCLIP) |
| ![Star][s21] <br> [**Photo-Realistic Image Restoration in the Wild with Controlled Vision-Language Models**](https://doi.org/10.1109/cvprw63382.2024.00658) <br> | CVPRW | 2024-04 | [Github](https://github.com/Algolzw/daclip-uir) |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://doi.org/10.1109/trpms.2025.3628646) <br> | TRPMS | 2024-08 | - |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://doi.org/10.1109/tmm.2025.3535316) <br> | TMM | 2024-11 | - |
| [**Leveraging vision-language prompts for real-world image restoration and enhancement**](https://doi.org/10.1016/j.cviu.2024.104222) <br> | CVIU | 2024-11 | - |
| ![Star][s9] <br> [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) <br> | ICLR | 2024-12 | [Github](https://github.com/mrluin/UniRestorer) |
| ![Star][s23] <br> [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/xianggkl/VLU-Net) |
| ![Star][s24] <br> [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://doi.org/10.1609/aaai.v40i11.37846) <br> | AAAI | 2025-08 | [Github](https://github.com/sxfly99/FGResQ) |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) <br> | Scientific Reports | 2025-08 | - |
| ![Star][s25] <br> [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) <br> | Scientific Reports | 2025-11 | [Github](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| [**Learning Ordinal Degradation Representations with Textual Priors for Diffusion-Based Blind Image Super-Resolution**](https://arxiv.org/abs/2512.10340) <br> | arXiv | 2025-12 | [Project](https://shyandram.dev/projects/diffusion-sr.html) |
| [**Vision-Language Model Guided Image Restoration**](https://doi.org/10.1016/j.imavis.2026.106091) <br> | IVC | 2025-12 | - |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) <br> | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| ![Star][s26] <br> [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://doi.org/10.1109/tip.2026.3671639) <br> | TIP | 2026-02 | [Github](https://github.com/nathan66666/DACESR) |
| ![Star][s27] <br> [**LEIQ-Assessor: Multi-dimensional Quality Assessment of Low-light Enhanced Images via Multi-task Learning**](https://doi.org/10.1109/qomex69967.2026.11618385) <br> | QoMEX | 2026-06 | [Github](https://github.com/sunwei925/LEIQ-Assessor) |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) <br> | arXiv | 2026-08 | - |

#### <a id="12-language-side">1.2 Language side</a>

##### <a id="121-soft-prompts">1.2.1 Soft prompts</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s1] <br> [**Exploring CLIP for Assessing the Look and Feel of Images**](https://doi.org/10.1609/aaai.v37i2.25353) <br> | AAAI | 2022-07 | [Github](https://github.com/IceClear/CLIP-IQA) |
| ![Star][s28] <br> [**Iterative Prompt Learning for Unsupervised Backlit Image Enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Liang_Iterative_Prompt_Learning_for_Unsupervised_Backlit_Image_Enhancement_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/ZhexinLiang/CLIP-LIT) |
| [**CLIP Guided Image-perceptive Prompt Learning for Image Enhancement**](https://arxiv.org/abs/2311.03943) <br> | arXiv | 2023-11 | - |
| ![Star][s29] <br> [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/open-mmlab/PowerPaint) |
| ![Star][s30] <br> [**Low-light Image Enhancement via CLIP-Fourier Guided Wavelet Diffusion**](https://doi.org/10.1145/3764933) <br> | TOMM | 2024-01 | [Github](https://github.com/hejh8/CFWD) |
| ![Star](https://img.shields.io/github/stars/Yaphabates/RESTORE_.svg?style=social&label=Star) <br> [**RESTORE: Towards Feature Shift for Vision-Language Prompt Learning**](https://arxiv.org/abs/2403.06136) <br> | arXiv | 2024-03 | [Github](https://github.com/Yaphabates/RESTORE_) |
| ![Star][s31] <br> [**Underwater image enhancement by diffusion model with customized CLIP-classifier**](https://doi.org/10.1016/j.patcog.2025.112232) <br> | PR | 2024-05 | [Github](https://github.com/OUCVisionGroup/CLIP-UIE) |
| [**Unsupervised Image Prior via Prompt Learning and CLIP Semantic Guidance for Low-Light Image Enhancement**](https://doi.org/10.1109/cvprw63382.2024.00604) <br> | CVPRW | 2024-05 | [Project](https://github.com/igor-morawski/NTIRE24) |
| ![Star][s32] <br> [**CLIP-AGIQA: Boosting the Performance of AI-Generated Image Quality Assessment with CLIP**](https://doi.org/10.1007/978-3-031-78125-4_4) <br> | ICPR | 2024-08 | [Github](https://github.com/wzczc/CLIP-AGIQA) |
| ![Star][s33] <br> [**Perceive-IR: Learning to Perceive Degradation Better for All-in-One Image Restoration**](https://doi.org/10.1109/tip.2025.3566300) <br> | TIP | 2024-08 | [Github](https://github.com/House-yuyu/Perceive-IR) |
| ![Star][s34] <br> [**Contourlet Residual for Prompt Learning Enhanced Infrared Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/391_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/hey-it-s-me/CoRPLE) |
| ![Star][s35] <br> [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/jiaqixuac/WResVLM) |
| [**Adaptive Fuzzy Degradation Perception Based on CLIP Prior for All-in-One Image Restoration**](https://doi.org/10.1109/tfuzz.2024.3512864) <br> | TFS | 2024-12 | [Project](https://github.com/jackliu63656/ADPforAIR) |
| ![Star][s36] <br> [**Leveraging Content and Context Cues for Low-Light Image Enhancement**](https://doi.org/10.1109/tmm.2025.3543047) <br> | TMM | 2024-12 | [Github](https://github.com/igor-morawski/tmm-sem) |
| ![Star][s37] <br> [**Unveiling the Underwater World: CLIP Perception Model-Guided Underwater Image Enhancement**](https://doi.org/10.1016/j.patcog.2025.111395) <br> | PR | 2025-01 | [Github](https://github.com/Ave001025/UIE_CLIP) |
| ![Star][s10] <br> [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://doi.org/10.1109/ISCAS56072.2025.11043366) <br> | ISCAS | 2025-02 | [Github](https://github.com/JunFu1995/CLIP-DQA) |
| ![Star][s38] <br> [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/ZhehuiWu/MP-HSIR) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | - |
| [**Controlling vision-language model for enhancing image restoration**](https://doi.org/10.1016/j.imavis.2025.105538) <br> | IVC | 2025-04 | - |
| [**DA2Diff: Exploring Degradation-aware Adaptive Diffusion Priors for All-in-One Weather Restoration**](https://arxiv.org/abs/2504.05135) <br> | arXiv | 2025-04 | - |
| ![Star][s39] <br> [**UDAN-CLIP: Diffusion attention network with contrastive language-image joint learning for underwater image enhancement**](https://doi.org/10.1016/j.patcog.2026.113573) <br> | PR | 2025-05 | [Github](https://github.com/BRAIN-Lab-AI/UDAN-CLIP) |
| ![Star][s40] <br> [**When Schrödinger Bridge Meets Real-World Image Dehazing with Unpaired Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Lan_When_Schrodinger_Bridge_Meets_Real-World_Image_Dehazing_with_Unpaired_Training_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/ywxjm/DehazeSB) |
| ![Star][s41] <br> [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) <br> | ICML | 2025-08 | [Github](https://github.com/xiao-mi-d/Q-CLIP) |
| [**TextMEF: Text-guided Prompt Learning for Multi-exposure Image Fusion**](https://www.ijcai.org/proceedings/2025/175) <br> | IJCAI | 2025-08 | - |
| ![Star](https://img.shields.io/github/stars/GaoMY-521/causality-guided-prompt-learning.svg?style=social&label=Star) <br> [**Causality-guided Prompt Learning for Vision-language Models via Visual Granulation**](https://openaccess.thecvf.com/content/ICCV2025/html/Gao_Causality-guided_Prompt_Learning_for_Vision-language_Models_via_Visual_Granulation_ICCV_2025_paper.html) <br> | ICCV | 2025-09 | [Github](https://github.com/GaoMY-521/causality-guided-prompt-learning) |
| [**CLIP-DQA V2: Exploring CLIP for Dehazed Image Quality Assessment From a Fragment-Level Perspective**](https://doi.org/10.1109/lsp.2025.3615082) <br> | IEEE SPL | 2025-09 | - |
| ![Star][s42] <br> [**Parameter-Efficient Adaptation of mPLUG-Owl2 via Pixel-Level Visual Prompts for NR-IQA**](https://arxiv.org/abs/2509.03494) <br> | arXiv | 2025-09 | [Github](https://github.com/yahya-ben/mplug2-vp-for-nriqa) |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://doi.org/10.1109/ICASSP55912.2026.11462118) <br> | ICASSP | 2026-01 | - |
| ![Star][s43] <br> [**S3-CLIP: Video Super Resolution for Person-ReID**](https://doi.org/10.1109/wacvw68408.2026.00174) <br> | WACVW | 2026-01 | [Github](https://github.com/TomasDelaney/S3-CLIP) |
| ![Star][s44] <br> [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) <br> | CVPR | 2026-02 | [Github](https://github.com/FluoCLIP/FluoCLIP) |
| ![Star](https://img.shields.io/github/stars/OUC-YER/SePL-DeepfakeDetection.svg?style=social&label=Star) <br> [**Generalizable Face Forgery Detection via Separable Prompt Learning**](https://arxiv.org/abs/2604.17307) <br> | arXiv | 2026-04 | [Github](https://github.com/OUC-YER/SePL-DeepfakeDetection) |
| [**Leveraging Text-Modulated Semantic Guidance for Low-Light Endoscopic Image Enhancement**](https://doi.org/10.1109/tmi.2026.3694909) <br> | TMI | 2026-05 | - |
| ![Star][s45] <br> [**Simon-SR: Spatially Adaptive Modulation and Visual Prompt Adaptation for Text-Reinforced Super-Resolution**](https://arxiv.org/abs/2607.09351) <br> | arXiv | 2026-07 | [Github](https://github.com/CHT05017/ICAIS26-SimonSR) |
| [**UBLLIE: Unified Backlight and Low-Light Image Enhancement**](https://arxiv.org/abs/2608.04429) <br> | arXiv | 2026-08 | [Project](https://github.com/Yassmin-Yassin/UBLLIE) |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) <br> | arXiv | 2026-08 | - |
| [**Make blind image quality assessment versatile via learning text-general prompts and dataset-specific prototypes**](https://arxiv.org/abs/2612.22295) <br> | arXiv | 2026-12 | - |

##### <a id="122-instruction-tuning">1.2.2 Instruction tuning</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) <br> | EMNLP | 2023-03 | - |
| ![Star][s3] <br> [**Visual Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html) <br> | NeurIPS | 2023-04 | [Github](https://github.com/haotian-liu/LLaVA) |
| ![Star][s46] <br> [**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a6a435e75419a836fe47ab6793623e6-Abstract-Conference.html) <br> | NeurIPS | 2023-05 | [Github](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) |
| ![Star][s47] <br> [**LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html) <br> | NeurIPS | 2023-06 | [Github](https://github.com/microsoft/LLaVA-Med) |
| ![Star][s48] <br> [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) <br> | CVPR | 2023-08 | [Github](https://github.com/JIA-Lab-research/LISA) |
| [**Guiding Instruction-based Image Editing via Multimodal Large Language Models**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f0e91b1314fa5eabf1d7ef6d1561ecec-Abstract-Conference.html) <br> | ICLR | 2023-09 | [Project](https://mllm-ie.github.io) |
| ![Star][s3] <br> [**Improved Baselines with Visual Instruction Tuning**](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html) <br> | CVPR | 2023-10 | [Github](https://github.com/haotian-liu/LLaVA) |
| ![Star][s49] <br> [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) <br> | ECCV | 2023-11 | [Github](https://github.com/JIA-Lab-research/LLMGA) |
| ![Star][s50] <br> [**Q-Instruct: Improving Low-Level Visual Abilities for Multi-Modality Foundation Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Q-Instruct_Improving_Low-level_Visual_Abilities_for_Multi-modality_Foundation_Models_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/Q-Future/Q-Instruct) |
| ![Star][s5] <br> [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s51] <br> [**Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels**](https://proceedings.mlr.press/v235/wu24ah.html) <br> | ICML | 2023-12 | [Github](https://github.com/Q-Future/Q-Align) |
| ![Star][s52] <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| ![Star][s5] <br> [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://doi.org/10.1109/tip.2025.3639998) <br> | TIP | 2024-05 | [Github](https://github.com/XPixelGroup/DepictQA) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) <br> | NeurIPS | 2024-07 | - |
| ![Star][s53] <br> [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) <br> | ECCV | 2024-07 | [Github](https://github.com/IntMeGroup/UniProcessor) |
| ![Star][s54] <br> [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/SkyworkAI/Vitron) |
| ![Star][s55] <br> [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/robbyant-research/MagicQuill) |
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) <br> | arXiv | 2024-12 | - |
| ![Star][s56] <br> [**Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution**](https://openaccess.thecvf.com/content/CVPR2025/html/You_Teaching_Large_Language_Models_to_Regress_Accurate_Image_Quality_Scores_CVPR_2025_paper.html) <br> | CVPR | 2025-01 | [Github](https://github.com/zhiyuanyou/DeQA-Score) |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-03 | - |
| ![Star][s57] <br> [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/nonwhy/PURE) |
| ![Star][s58] <br> [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/LYL1015/JarvisIR) |
| ![Star][s59] <br> [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) <br> | arXiv | 2025-04 | [Github](https://github.com/yeppp27/Q-Adapt) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) <br> | arXiv | 2025-04 | - |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) <br> | arXiv | 2025-05 | - |
| ![Star][s60] <br> [**MonetGPT: Solving Puzzles Enhances MLLMs' Image Retouching Skills**](https://doi.org/10.1145/3730926) <br> | TOG | 2025-05 | [Github](https://github.com/niladridutt/monetGPT) |
| ![Star][s61] <br> [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-05 | [Github](https://github.com/aimagelab/DICE) |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) <br> | NeurIPS | 2025-06 | - |
| ![Star][s62] <br> [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) <br> | NeurIPS | 2025-06 | [Github](https://github.com/LYL1015/JarvisArt) |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) <br> | arXiv | 2025-08 | - |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) <br> | arXiv | 2025-09 | - |
| ![Star][s64] <br> [**LaTo: Landmark-Tokenized Diffusion Transformer for Fine-Grained Human Face Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/074b0ec9ba8709ce2d14cd46ea7294e9-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/alibaba/landmark-tokenized-dit) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) <br> | ECCV | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| ![Star][s65] <br> [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://doi.org/10.1609/aaai.v40i6.42464) <br> | AAAI | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| ![Star][s66] <br> [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) <br> | arXiv | 2025-11 | [Github](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://doi.org/10.1609/aaai.v40i8.37544) <br> | AAAI | 2025-12 | - |
| ![Star][s67] <br> [**Robust-R1: Degradation-Aware Reasoning for Robust Visual Understanding**](https://doi.org/10.1609/aaai.v40i11.37902) <br> | AAAI | 2025-12 | [Github](https://github.com/jqtangust/Robust-R1) |
| [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-12 | [Project](https://github.com/lwq20020127/UARE) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) <br> | NeurIPS | 2026-01 | - |
| ![Star][s13] <br> [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://doi.org/10.1007/978-3-032-37026-6_34) <br> | ECCV | 2026-01 | [Github](https://github.com/EthanLiang99/Zoom-IQA) |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://doi.org/10.1109/tcsvt.2026.3734768) <br> | TCSVT | 2026-02 | - |
| [**Global-Local Dual Perception for MLLMs in High-Resolution Text-Rich Image Translation**](https://eccv.ecva.net/virtual/2026/poster/5236) <br> | ECCV | 2026-02 | [Project](https://github.com/JunxinLu001/GLoTran) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) <br> | arXiv | 2026-02 | - |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | - |
| ![Star][s68] <br> [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) <br> | arXiv | 2026-03 | [Github](https://github.com/YuxuanJJ/Q-Tacit) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) <br> | ECCV | 2026-03 | - |
| [**EditCaption: Human-Refined SFT and HAE-DPO for Image Editing Instruction Synthesis**](https://arxiv.org/abs/2604.08213) <br> | arXiv | 2026-04 | - |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) <br> | arXiv | 2026-04 | - |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Zhang_Redefining_Quality_Criteria_and_Distance-Aware_Score_Modeling_for_Image_Editing_CVPRW_2026_paper.html) <br> | CVPRW | 2026-04 | - |
| [**RIRF: Reasoning Image Restoration Framework**](https://arxiv.org/abs/2604.09511) <br> | arXiv | 2026-04 | - |
| ![Star][s69] <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| ![Star][s70] <br> [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://doi.org/10.1145/3799902.3811065) <br> | SIGGRAPH | 2026-04 | [Github](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) <br> | arXiv | 2026-05 | - |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) <br> | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| ![Star][s72] <br> [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/NothingIknow/VLM-CC) |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) <br> | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| ![Star][s73] <br> [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) <br> | CVPR Findings | 2026-06 | [Github](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | - |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) <br> | arXiv | 2026-06 | - |
| ![Star][s74] <br> [**Unified Multimodal Autoregressive Modeling with Shared Context—Visual Tokenizer is Key to Unification**](https://icml.cc/virtual/2026/poster/62086) <br> | ICML | 2026-06 | [Github](https://github.com/ShareLab-SII/UniAR) |
| ![Star][s75] <br> [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) <br> | NeurIPS | 2026-06 | [Github](https://github.com/nianbai006/SDG) |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) <br> | arXiv | 2026-07 | - |
| ![Star][s76] <br> [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) <br> | ECCV | 2026-07 | [Github](https://github.com/zibuyu-02/IQA-T1) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://doi.org/10.1109/tcsvt.2026.3716410) <br> | TCSVT | 2026-07 | - |
| ![Star][s77] <br> [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) <br> | ASME IDETC/CIE | 2026-07 | [Github](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) <br> | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://doi.org/10.1145/3767308.3836503) <br> | ACM MM | 2026-08 | - |
| ![Star][s18] <br> [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) <br> | arXiv | 2026-08 | [Github](https://github.com/jzhws/LLaVA-Assessor) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) <br> | arXiv | 2026-08 | - |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://doi.org/10.1145/3767308.3835726) <br> | ACM MM | 2026-09 | - |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) <br> | arXiv | 2026-09 | - |
| [**AdaRetouch: An Interleaved Vision-Language Agent for Adaptive Multi-Turn Image Retouching**](https://aclanthology.org/2026.emnlp-main.1565/) <br> | EMNLP | 2026-10 | - |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | - |
| ![Star][s78] <br> [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) <br> | arXiv | 2026-10 | [Github](https://github.com/heli-qi/EORestore-Agent) |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) <br> | arXiv | 2026-10 | - |
| ![Star][s79] <br> [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://doi.org/10.1145/3767308.3835531) <br> | ACM MM | 2026-10 | [Github](https://github.com/ggaojian/PrimitiveCAD) |
| ![Star][s80] <br> [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) <br> | arXiv | 2026-10 | [Github](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) <br> | arXiv | 2026-10 | - |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) <br> | arXiv | 2026-11 | - |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) <br> | arXiv | 2026-11 | - |
| [**NightIQA: A Comprehensive Dataset and Benchmark for MLLM-Based Nighttime Image Quality Assessment**](https://arxiv.org/abs/2611.04811) <br> | WACV | 2026-11 | - |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) <br> | arXiv | 2026-11 | - |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) <br> | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |

#### <a id="13-efficient-tuning-and-alignment">1.3 Efficient tuning and alignment</a>

##### <a id="131-adapters-and-low-rank-updates">1.3.1 Adapters and low-rank updates</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s81] <br> [**Parameter-Efficient Transfer Learning for NLP**](https://proceedings.mlr.press/v97/houlsby19a.html) <br> | ICML | 2019-02 | [Github](https://github.com/google-research/adapter-bert) |
| ![Star][s82] <br> [**LoRA: Low-Rank Adaptation of Large Language Models**](https://iclr.cc/virtual/2022/poster/6319) <br> | ICLR | 2021-06 | [Github](https://github.com/microsoft/LoRA) |
| ![Star][s83] <br> [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/google-research/google-research/tree/master/vila) |
| ![Star][s48] <br> [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) <br> | CVPR | 2023-08 | [Github](https://github.com/JIA-Lab-research/LISA) |
| ![Star][s22] <br> [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/cswry/SeeSR) |
| ![Star][s5] <br> [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s84] <br> [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/hhb072/MPerceiver-Code) |
| [**Incorporating Visual Experts to Resolve the Information Loss in Multimodal Large Language Models**](https://doi.org/10.24963/ijcai.2025/123) <br> | IJCAI | 2024-01 | - |
| ![Star](https://img.shields.io/github/stars/TempleX98/MoVA.svg?style=social&label=Star) <br> [**MoVA: Adapting Mixture of Vision Experts to Multimodal Context**](https://neurips.cc/virtual/2024/poster/93279) <br> | NeurIPS | 2024-04 | [Github](https://github.com/TempleX98/MoVA) |
| ![Star][s5] <br> [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://doi.org/10.1109/tip.2025.3639998) <br> | TIP | 2024-05 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s85] <br> [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) <br> | arXiv | 2024-06 | [Github](https://github.com/zht8506/UniQA) |
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) <br> | arXiv | 2024-06 | - |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) <br> | NeurIPS | 2024-07 | - |
| ![Star][s86] <br> [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Github](https://github.com/Kaiwen-Zhu/AgenticIR) |
| ![Star][s6] <br> [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) <br> | arXiv | 2024-10 | [Github](https://github.com/shallowdream204/LoRA-IR) |
| ![Star][s55] <br> [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/robbyant-research/MagicQuill) |
| ![Star][s87] <br> [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://doi.org/10.1109/tgrs.2026.3660506) <br> | TGRS | 2024-11 | [Github](https://github.com/chingheng0808/PromptHSI) |
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) <br> | arXiv | 2024-12 | - |
| ![Star][s88] <br> [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://doi.org/10.1007/s00371-026-04362-9) <br> | TVC | 2024-12 | [Github](https://github.com/QianfengY/TVI-Derain) |
| ![Star][s89] <br> [**HealthGPT: A Medical Large Vision-Language Model for Unifying Comprehension and Generation via Heterogeneous Knowledge Adaptation**](https://proceedings.mlr.press/v267/lin25n.html) <br> | ICML | 2025-02 | [Github](https://github.com/ZJU4HealthCare/HealthGPT) |
| ![Star][s23] <br> [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/xianggkl/VLU-Net) |
| [**Controlling vision-language model for enhancing image restoration**](https://doi.org/10.1016/j.imavis.2025.105538) <br> | IVC | 2025-04 | - |
| ![Star][s59] <br> [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) <br> | arXiv | 2025-04 | [Github](https://github.com/yeppp27/Q-Adapt) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) <br> | arXiv | 2025-04 | - |
| ![Star][s90] <br> [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) <br> | NeurIPS | 2025-05 | [Github](https://github.com/bryanswkim/Chain-of-Zoom) |
| ![Star][s91] <br> [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://doi.org/10.1109/tgrs.2025.3612420) <br> | TGRS | 2025-05 | [Github](https://github.com/Mr-Bamboo/SeG-SR) |
| ![Star][s61] <br> [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-05 | [Github](https://github.com/aimagelab/DICE) |
| [**Demystifying the Visual Quality Paradox in Multimodal Large Language Models**](https://arxiv.org/abs/2506.15645) <br> | arXiv | 2025-06 | - |
| ![Star][s92] <br> [**Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html) <br> | NeurIPS | 2025-06 | [Github](https://github.com/mingcv/TADiSR) |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) <br> | IJCAI | 2025-08 | - |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) <br> | arXiv | 2025-08 | - |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) <br> | Scientific Reports | 2025-08 | - |
| ![Star][s93] <br> [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) <br> | WACV | 2025-09 | [Github](https://github.com/drkkgy/NR_IQA_AGM) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://doi.org/10.1109/jstsp.2025.3627128) <br> | JSTSP | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**PixTalk: Controlling Photorealistic Image Processing and Editing with Language**](https://openaccess.thecvf.com/content/ICCV2025/html/Conde_PixTalk_Controlling_Photorealistic_Image_Processing_and_Editing_with_Language_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Project](https://github.com/mv-lab/pixtalk) |
| ![Star][s94] <br> [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://doi.org/10.1609/aaai.v40i7.37451) <br> | AAAI | 2025-11 | [Github](https://github.com/Jiabo-Liu/CLIPPan) |
| ![Star][s25] <br> [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) <br> | Scientific Reports | 2025-11 | [Github](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| ![Star][s95] <br> [**One-Step Diffusion Transformer for Controllable Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_One-Step_Diffusion_Transformer_for_Controllable_Real-World_Image_Super-Resolution_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/RedMediaTech/ODTSR) |
| ![Star][s96] <br> [**Revisiting MLLM Based Image Quality Assessment: Errors and Remedy**](https://doi.org/10.1609/aaai.v40i11.37908) <br> | AAAI | 2025-11 | [Github](https://github.com/2kxx/Q-Scorer) |
| [**Semantics and Content Matter: Towards Multi-Prior Hierarchical Mamba for Image Deraining**](https://doi.org/10.1609/aaai.v40i14.38213) <br> | AAAI | 2025-11 | - |
| [**Vision-Language Model Guided Image Restoration**](https://doi.org/10.1016/j.imavis.2026.106091) <br> | IVC | 2025-12 | - |
| ![Star][s97] <br> [**Edit2Restore: Few-Shot Image Restoration via Parameter-Efficient Adaptation of Pre-trained Editing Models**](https://arxiv.org/abs/2601.03391) <br> | ECCV WS (LoViF) | 2026-01 | [Github](https://github.com/makinyilmaz/Edit2Restore) |
| ![Star][s26] <br> [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://doi.org/10.1109/tip.2026.3671639) <br> | TIP | 2026-02 | [Github](https://github.com/nathan66666/DACESR) |
| ![Star][s44] <br> [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) <br> | CVPR | 2026-02 | [Github](https://github.com/FluoCLIP/FluoCLIP) |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://doi.org/10.1609/aaai.v40i15.38261) <br> | AAAI | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| ![Star][s98] <br> [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) <br> | ECCV | 2026-03 | [Github](https://github.com/IntMeGroup/EditHF) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://doi.org/10.1016/j.displa.2026.103494) <br> | Displays | 2026-03 | - |
| ![Star][s99] <br> [**Real-world unified denoising for multi-organ fast MRI: a large-scale prospective validation**](https://www.nature.com/articles/s41746-026-02548-y) <br> | npj Digital Medicine | 2026-03 | [Github](https://github.com/cgqzsyc/Real-world_MRI_Denoising) |
| ![Star][s100] <br> [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/saic-fi/RAR) |
| ![Star][s101] <br> [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/shreshthsaini/Beyond8Bits) |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Zhang_Redefining_Quality_Criteria_and_Distance-Aware_Score_Modeling_for_Image_Editing_CVPRW_2026_paper.html) <br> | CVPRW | 2026-04 | - |
| ![Star][s69] <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| ![Star][s70] <br> [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://doi.org/10.1145/3799902.3811065) <br> | SIGGRAPH | 2026-04 | [Github](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) <br> | arXiv | 2026-05 | - |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) <br> | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| ![Star][s102] <br> [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) <br> | arXiv | 2026-05 | [Github](https://github.com/GeorgeMLP/sketch_edit) |
| ![Star][s72] <br> [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/NothingIknow/VLM-CC) |
| ![Star][s103] <br> [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://doi.org/10.1109/qomex69967.2026.11618383) <br> | QoMEX | 2026-06 | [Github](https://github.com/swarna96/DAL-PCQA) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) <br> | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) <br> | arXiv | 2026-06 | - |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) <br> | arXiv | 2026-06 | - |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) <br> | arXiv | 2026-06 | - |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) <br> | ICML | 2026-07 | - |
| ![Star][s17] <br> [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://doi.org/10.1016/j.isprsjprs.2026.07.028) <br> | ISPRS JPRS | 2026-07 | [Github](https://github.com/zzaiyan/CoRE-UIR) |
| ![Star][s104] <br> [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) <br> | arXiv | 2026-07 | [Github](https://github.com/sunwei925/DroneIQA-VLE) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://doi.org/10.1109/tcsvt.2026.3716410) <br> | TCSVT | 2026-07 | - |
| ![Star][s105] <br> [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://doi.org/10.1109/jiot.2026.3711070) <br> | IoT-J | 2026-07 | [Github](https://github.com/liujianpu/PTFuse) |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) <br> | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) <br> | arXiv | 2026-09 | - |
| ![Star][s106] <br> [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) <br> | ACCV | 2026-09 | [Github](https://github.com/suleymanaslan/imir) |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://doi.org/10.1145/3767308.3835726) <br> | ACM MM | 2026-09 | - |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) <br> | ECCVW | 2026-10 | - |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | - |
| ![Star][s78] <br> [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) <br> | arXiv | 2026-10 | [Github](https://github.com/heli-qi/EORestore-Agent) |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) <br> | WACV | 2026-10 | - |
| ![Star][s80] <br> [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) <br> | arXiv | 2026-10 | [Github](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) <br> | arXiv | 2026-11 | - |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) <br> | arXiv | 2026-11 | - |
| [**Beyond Additive Composition: Interventional Modeling of State-Dependent Cross-Degradation Responses for Composite Image Restoration**](https://arxiv.org/abs/2611.23889) <br> | arXiv | 2026-11 | - |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) <br> | arXiv | 2026-11 | - |
| [**Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit**](https://arxiv.org/abs/2611.22564) <br> | arXiv | 2026-11 | - |
| ![Star][s107] <br> [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/agentic-ct-iqa) |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) <br> | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**Boosting Continual Blind Image Quality Assessment with Distribution-Guided Mixture-of-Experts Adapters**](https://arxiv.org/abs/2612.24309) <br> | arXiv | 2026-12 | - |
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) <br> | arXiv | 2026-12 | - |
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) <br> | arXiv | 2026-12 | - |

##### <a id="132-frozen-backbone-and-trained-interface">1.3.2 Frozen backbone and trained interface</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Flamingo: a Visual Language Model for Few-Shot Learning**](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html) <br> | NeurIPS | 2022-04 | [Project](https://deepmind.google/blog/tackling-multiple-tasks-with-a-single-visual-language-model/) |
| ![Star][s46] <br> [**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**](https://proceedings.mlr.press/v202/li23q.html) <br> | ICML | 2023-01 | [Github](https://github.com/salesforce/LAVIS/tree/main/projects/blip2) |
| ![Star](https://img.shields.io/github/stars/kohjingyu/fromage.svg?style=social&label=Star) <br> [**Grounding Language Models to Images for Multimodal Inputs and Outputs**](https://icml.cc/virtual/2023/poster/24921) <br> | ICML | 2023-01 | [Github](https://github.com/kohjingyu/fromage) |
| ![Star](https://img.shields.io/github/stars/NVlabs/prismer.svg?style=social&label=Star) <br> [**Prismer: A Vision-Language Model with Multi-Task Experts**](https://openreview.net/forum?id=R7H43YD6Lo) <br> | TMLR | 2023-03 | [Github](https://github.com/NVlabs/prismer) |
| ![Star][s83] <br> [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/google-research/google-research/tree/master/vila) |
| ![Star][s46] <br> [**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a6a435e75419a836fe47ab6793623e6-Abstract-Conference.html) <br> | NeurIPS | 2023-05 | [Github](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) |
| ![Star][s21] <br> [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) <br> | ICLR | 2023-10 | [Github](https://github.com/Algolzw/daclip-uir) |
| ![Star](https://img.shields.io/github/stars/ziqipang/LM4VisualEncoding.svg?style=social&label=Star) <br> [**Frozen Transformers in Language Models Are Effective Visual Encoder Layers**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/03cd3cf3f74d4f9ce5958de269960884-Abstract-Conference.html) <br> | ICLR | 2023-10 | [Github](https://github.com/ziqipang/LM4VisualEncoding) |
| [**CoSeR: Bridging image and language for cognitive super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_CoSeR_Bridging_Image_and_Language_for_Cognitive_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Project](https://github.com/VINHYU/CoSeR) |
| ![Star][s108] <br> [**Improving Image Restoration through Removing Degradations in Textual Representations**](https://openaccess.thecvf.com/content/CVPR2024/html/Lin_Improving_Image_Restoration_through_Removing_Degradations_in_Textual_Representations_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/mrluin/TextualDegRemoval) |
| ![Star][s84] <br> [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/hhb072/MPerceiver-Code) |
| [**Incorporating Visual Experts to Resolve the Information Loss in Multimodal Large Language Models**](https://doi.org/10.24963/ijcai.2025/123) <br> | IJCAI | 2024-01 | - |
| ![Star][s109] <br> [**InstructIR: High-Quality Image Restoration Following Human Instructions**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5238_ECCV_2024_paper.php) <br> | ECCV | 2024-01 | [Github](https://github.com/mv-lab/InstructIR) |
| ![Star][s110] <br> [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/zh460045050/V2L-Tokenizer) |
| ![Star][s111] <br> [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://doi.org/10.1109/bibm62325.2024.10822519) <br> | BIBM | 2024-03 | [Github](https://github.com/hao1635/LEDA) |
| ![Star][s112] <br> [**Transfer CLIP for Generalizable Image Denoising**](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Transfer_CLIP_for_Generalizable_Image_Denoising_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/alwaysuu/CLIPDenoising) |
| ![Star][s113] <br> [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) <br> | arXiv | 2024-05 | [Github](https://github.com/bytetriper/LM4LV) |
| ![Star][s85] <br> [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) <br> | arXiv | 2024-06 | [Github](https://github.com/zht8506/UniQA) |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3629686) <br> | TCSVT | 2024-07 | - |
| ![Star][s53] <br> [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) <br> | ECCV | 2024-07 | [Github](https://github.com/IntMeGroup/UniProcessor) |
| ![Star][s6] <br> [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) <br> | arXiv | 2024-10 | [Github](https://github.com/shallowdream204/LoRA-IR) |
| ![Star](https://img.shields.io/github/stars/MIV-XJTU/FLAME.svg?style=social&label=Star) <br> [**FLAME: Frozen Large Language Models Enable Data-Efficient Language-Image Pre-training**](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_FLAME_Frozen_Large_Language_Models_Enable_Data-Efficient_Language-Image_Pre-training_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/MIV-XJTU/FLAME) |
| ![Star][s87] <br> [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://doi.org/10.1109/tgrs.2026.3660506) <br> | TGRS | 2024-11 | [Github](https://github.com/chingheng0808/PromptHSI) |
| ![Star][s114] <br> [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://doi.org/10.1109/tip.2025.3627860) <br> | TIP | 2025-03 | [Github](https://github.com/RongxinL/CyclicPrompt) |
| ![Star][s59] <br> [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) <br> | arXiv | 2025-04 | [Github](https://github.com/yeppp27/Q-Adapt) |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://doi.org/10.1109/icme59968.2025.11209564) <br> | ICME | 2025-04 | - |
| ![Star][s115] <br> [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) <br> | NeurIPS | 2025-05 | [Github](https://github.com/PKU-YuanGroup/ImgEdit) |
| ![Star](https://img.shields.io/github/stars/Tambe-Lab/GaussianVision.svg?style=social&label=Star) <br> [**GaussianVision: Vision-Language Alignment from Compressed Image Representations using 2D Gaussian Splatting**](https://openaccess.thecvf.com/content/CVPR2026/html/Omri_GaussianVision_Vision-Language_Alignment_from_Compressed_Image_Representations_using_2D_Gaussian_CVPR_2026_paper.html) <br> | CVPR | 2025-09 | [Github](https://github.com/Tambe-Lab/GaussianVision) |
| ![Star][s116] <br> [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://doi.org/10.1109/access.2025.3604810) <br> | IEEE Access | 2025-09 | [Github](https://github.com/mskimS2/GuideCAD) |
| ![Star][s117] <br> [**LucidFlux: Caption-Free Universal Image Restoration via a Large-Scale Diffusion Transformer**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8ac80f6cdd1fffc43a4ba4ba49f40186-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/W2GenAI-Lab/LucidFlux) |
| ![Star][s93] <br> [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) <br> | WACV | 2025-09 | [Github](https://github.com/drkkgy/NR_IQA_AGM) |
| ![Star][s118] <br> [**FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_FAPE-IR_Frequency-Aware_Planning_and_Execution_Framework_for_All-in-One_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/Programmergg/FAPE-IR) |
| ![Star][s119] <br> [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) <br> | arXiv | 2025-11 | [Github](https://github.com/itu-biai/medsiglip-ldct-iqa) |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://doi.org/10.1109/tcsvt.2026.3734768) <br> | TCSVT | 2026-02 | - |
| [**CDSM-Net: Mixed Degradation-Aware Image Restoration via Vision–Language Guidance and Multi-Label Semantic Modulation**](https://doi.org/10.1109/access.2026.3677023) <br> | IEEE Access | 2026-03 | - |
| ![Star][s100] <br> [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/saic-fi/RAR) |
| ![Star][s120] <br> [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) <br> | CVPRW | 2026-05 | [Github](https://github.com/yousranb/CT-DEGRADBENCH) |
| ![Star][s121] <br> [**CMDiff: Cross Modality Guidance for Guided Thermal Super-Resolution with Diffusion Models**](https://doi.org/10.1109/ijcnn69854.2026.11728971) <br> | IJCNN | 2026-06 | [Github](https://github.com/xjcong404/CMDiff) |
| ![Star][s14] <br> [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://doi.org/10.1109/ICME66108.2026.11790760) <br> | ICME | 2026-06 | [Github](https://github.com/YMlinfeng/MST-CLIPIQA) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) <br> | arXiv | 2026-06 | - |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) <br> | arXiv | 2026-06 | - |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) <br> | arXiv | 2026-06 | - |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) <br> | ICML | 2026-07 | - |
| ![Star][s17] <br> [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://doi.org/10.1016/j.isprsjprs.2026.07.028) <br> | ISPRS JPRS | 2026-07 | [Github](https://github.com/zzaiyan/CoRE-UIR) |
| ![Star][s122] <br> [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://doi.org/10.1109/tip.2026.3715751) <br> | TIP | 2026-07 | [Github](https://github.com/fanamber831/DCMPC-Net) |
| [**Stage-Aware Robust Multimodal Prior Guidance for Diffusion-Based Image Super-Resolution**](https://www.mdpi.com/2079-9292/15/14/3059) <br> | Electronics | 2026-07 | - |
| ![Star][s123] <br> [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) <br> | arXiv | 2026-08 | [Github](https://github.com/Cad-Kernel/MIRAGE-CAD) |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) <br> | arXiv | 2026-08 | - |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) <br> | NeurIPS | 2026-09 | - |
| ![Star][s106] <br> [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) <br> | ACCV | 2026-09 | [Github](https://github.com/suleymanaslan/imir) |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) <br> | arXiv | 2026-10 | - |
| ![Star][s124] <br> [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) <br> | arXiv | 2026-10 | [Github](https://github.com/lolo123-123/VGCap) |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) <br> | ECCVW | 2026-10 | - |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | - |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) <br> | WACV | 2026-10 | - |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) <br> | arXiv | 2026-11 | - |
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) <br> | arXiv | 2026-12 | - |
| [**FourRestore: Exploring Lightweight Architectures for Composite Image Restoration**](https://arxiv.org/abs/2612.13873) <br> | WACV WS (WVAQ) | 2026-12 | - |
| [**Looped Conditioning for Generative Image Restoration**](https://arxiv.org/abs/2612.10918) <br> | arXiv | 2026-12 | - |

##### <a id="133-reward-based-alignment">1.3.3 Reward-based alignment</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s125] <br> [**StylerDALLE: Language-Guided Style Transfer Using a Vector-Quantized Tokenizer of a Large-Scale Generative Model**](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_StylerDALLE_Language-Guided_Style_Transfer_Using_a_Vector-Quantized_Tokenizer_of_a_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/zipengxuc/StylerDALLE) |
| ![Star][s58] <br> [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/LYL1015/JarvisIR) |
| ![Star][s90] <br> [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) <br> | NeurIPS | 2025-05 | [Github](https://github.com/bryanswkim/Chain-of-Zoom) |
| ![Star][s62] <br> [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) <br> | NeurIPS | 2025-06 | [Github](https://github.com/LYL1015/JarvisArt) |
| [**Q-Ponder: A Unified Training Pipeline for Reasoning-based Visual Quality Assessment**](https://arxiv.org/abs/2506.05384) <br> | arXiv | 2025-06 | [Project](https://github.com/vivoCameraResearch/Q-Ponder) |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| ![Star][s126] <br> [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) <br> | CVPR | 2025-06 | [Github](https://github.com/alexlai2860/SnowMaster) |
| ![Star][s127] <br> [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://doi.org/10.1609/aaai.v40i15.38285) <br> | AAAI | 2025-06 | [Github](https://github.com/xuanyuzhang21/VQ-Insight) |
| ![Star][s128] <br> [**Refine-IQA: Multi-Stage Reinforcement Finetuning for Perceptual Image Quality Assessment**](https://doi.org/10.1609/aaai.v40i27.39387) <br> | AAAI | 2025-08 | [Github](https://github.com/jzhws/VisualQualityAssessment-RL-Trainer) |
| ![Star][s129] <br> [**Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/bytedance/EvoQuality) |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) <br> | arXiv | 2025-11 | - |
| ![Star][s130] <br> [**UniGen-1.5: Enhancing Image Generation and Editing through Reward Unification in RL**](https://openaccess.thecvf.com/content/CVPR2026/html/Tian_UniGen-1.5_Enhancing_Image_Generation_and_Editing_through_Reward_Unification_in_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/apple-aiml-research/ml-unigen) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://doi.org/10.1609/aaai.v40i8.37544) <br> | AAAI | 2025-12 | - |
| ![Star][s131] <br> [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) <br> | ECCV | 2025-12 | [Github](https://github.com/JIA-Lab-research/RePlan) |
| ![Star][s67] <br> [**Robust-R1: Degradation-Aware Reasoning for Robust Visual Understanding**](https://doi.org/10.1609/aaai.v40i11.37902) <br> | AAAI | 2025-12 | [Github](https://github.com/jqtangust/Robust-R1) |
| ![Star][s132] <br> [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) <br> | arXiv | 2026-01 | [Github](https://github.com/aba122/Q-Hawkeye) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) <br> | NeurIPS | 2026-01 | - |
| ![Star][s13] <br> [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://doi.org/10.1007/978-3-032-37026-6_34) <br> | ECCV | 2026-01 | [Github](https://github.com/EthanLiang99/Zoom-IQA) |
| ![Star][s133] <br> [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) <br> | ICML | 2026-02 | [Github](https://github.com/langmanbusi/CoCoEdit) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) <br> | arXiv | 2026-02 | - |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) <br> | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| ![Star][s68] <br> [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) <br> | arXiv | 2026-03 | [Github](https://github.com/YuxuanJJ/Q-Tacit) |
| ![Star][s101] <br> [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/shreshthsaini/Beyond8Bits) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) <br> | ECCV | 2026-03 | - |
| [**EditCaption: Human-Refined SFT and HAE-DPO for Image Editing Instruction Synthesis**](https://arxiv.org/abs/2604.08213) <br> | arXiv | 2026-04 | - |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2026-04 | - |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) <br> | arXiv | 2026-04 | - |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) <br> | AAAI | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| ![Star][s70] <br> [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://doi.org/10.1145/3799902.3811065) <br> | SIGGRAPH | 2026-04 | [Github](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) <br> | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) <br> | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| ![Star][s134] <br> [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) <br> | NeurIPS | 2026-05 | [Github](https://github.com/xsyshuishui/Opera) |
| ![Star][s135] <br> [**Stable-Layers: Fine-Tuning Image Layer Decomposition Models with VLM-Scored Reinforcement Learning**](https://arxiv.org/abs/2605.30257) <br> | arXiv | 2026-05 | [Github](https://github.com/Stability-AI/Stable-Layers) |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) <br> | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| ![Star][s73] <br> [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) <br> | CVPR Findings | 2026-06 | [Github](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | - |
| ![Star][s136] <br> [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) <br> | ICML | 2026-06 | [Github](https://github.com/PolyX-Research/Robust-U1) |
| ![Star][s16] <br> [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) <br> | NeurIPS | 2026-06 | [Github](https://github.com/narthchin/Tool-IQA) |
| ![Star][s75] <br> [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) <br> | NeurIPS | 2026-06 | [Github](https://github.com/nianbai006/SDG) |
| ![Star][s76] <br> [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) <br> | ECCV | 2026-07 | [Github](https://github.com/zibuyu-02/IQA-T1) |
| ![Star][s77] <br> [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) <br> | ASME IDETC/CIE | 2026-07 | [Github](https://github.com/AdityaJoglekar/Ortho2CAD) |
| ![Star][s137] <br> [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) <br> | AAAI | 2026-08 | [Github](https://github.com/jyfu-vcl/CodecArena_public) |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://doi.org/10.1145/3767308.3836503) <br> | ACM MM | 2026-08 | - |
| ![Star][s138] <br> [**MR-IQA-2: Faithful Image Quality Reflection via Fine-Grained Credit Assignment**](https://arxiv.org/abs/2608.18579) <br> | arXiv | 2026-08 | [Github](https://github.com/RobinY99/MR-IQA-2) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) <br> | arXiv | 2026-08 | - |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) <br> | arXiv | 2026-09 | - |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) <br> | arXiv | 2026-09 | - |
| [**AdaRetouch: An Interleaved Vision-Language Agent for Adaptive Multi-Turn Image Retouching**](https://aclanthology.org/2026.emnlp-main.1565/) <br> | EMNLP | 2026-10 | - |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) <br> | arXiv | 2026-10 | - |
| [**Of Chains and Gains: What Reinforcement Learning changes on Reasoning-based Image Quality Assessment**](https://arxiv.org/abs/2610.33203) <br> | arXiv | 2026-10 | - |
| ![Star][s79] <br> [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://doi.org/10.1145/3767308.3835531) <br> | ACM MM | 2026-10 | [Github](https://github.com/ggaojian/PrimitiveCAD) |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) <br> | arXiv | 2026-10 | - |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) <br> | arXiv | 2026-11 | - |
| [**NightIQA: A Comprehensive Dataset and Benchmark for MLLM-Based Nighttime Image Quality Assessment**](https://arxiv.org/abs/2611.04811) <br> | WACV | 2026-11 | - |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) <br> | arXiv | 2026-11 | - |
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) <br> | arXiv | 2026-12 | - |

---

### <a id="2-vlm-as-auxiliary">2. VLM as Auxiliary</a>

#### <a id="21-semantic-provider">2.1 Semantic Provider</a>

##### <a id="211-caption-and-text-conditioning">2.1.1 Caption and text conditioning</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s139] <br> [**Text-Guided Neural Image Inpainting**](https://doi.org/10.1145/3394171.3414017) <br> | ACM MM | 2020-04 | [Github](https://github.com/idealwhite/TDANet) |
| [**NÜWA-LIP: Language-guided Image Inpainting with Defect-free VQGAN**](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_NUWA-LIP_Language-Guided_Image_Inpainting_With_Defect-Free_VQGAN_CVPR_2023_paper.html) <br> | CVPR | 2022-02 | - |
| ![Star](https://img.shields.io/github/stars/cxm12/TGSR.svg?style=social&label=Star) <br> [**Rethinking Super-Resolution as Text-Guided Details Generation**](https://doi.org/10.1145/3503161.3547951) <br> | ACM MM | 2022-07 | [Github](https://github.com/cxm12/TGSR) |
| [**TIC: text-guided image colorization using conditional generative model**](https://doi.org/10.1007/s11042-023-15330-z) <br> | Multimedia Tools and Applications | 2022-08 | - |
| ![Star][s140] <br> [**UniColor: A Unified Framework for Multi-Modal Colorization with Transformer**](https://doi.org/10.1145/3550454.3555471) <br> | TOG | 2022-09 | [Github](https://github.com/luckyhzt/unicolor) |
| ![Star](https://img.shields.io/github/stars/timothybrooks/instruct-pix2pix.svg?style=social&label=Star) <br> [**InstructPix2Pix: Learning to Follow Image Editing Instructions**](https://openaccess.thecvf.com/content/CVPR2023/html/Brooks_InstructPix2Pix_Learning_To_Follow_Image_Editing_Instructions_CVPR_2023_paper.html) <br> | CVPR | 2022-11 | [Github](https://github.com/timothybrooks/instruct-pix2pix) |
| [**Imagen Editor and EditBench: Advancing and Evaluating Text-Guided Image Inpainting**](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Imagen_Editor_and_EditBench_Advancing_and_Evaluating_Text-Guided_Image_Inpainting_CVPR_2023_paper.html) <br> | CVPR | 2022-12 | - |
| [**SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_SmartBrush_Text_and_Shape_Guided_Object_Inpainting_With_Diffusion_Model_CVPR_2023_paper.html) <br> | CVPR | 2022-12 | - |
| ![Star][s141] <br> [**Text-Guided Mask-Free Local Image Retouching**](https://doi.org/10.1109/icme55011.2023.00473) <br> | ICME | 2022-12 | [Github](https://github.com/ZerunLiu/Text-Guided-Mask-Free-Local-Image-Retouching) |
| [**Improving Cross-modal Alignment for Text-Guided Image Inpainting**](https://aclanthology.org/2023.eacl-main.250/) <br> | EACL | 2023-01 | - |
| ![Star][s142] <br> [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://doi.org/10.1109/TVCG.2025.3550844) <br> | TVCG | 2023-02 | [Github](https://github.com/yunpeng1998/TextIR) |
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) <br> | EMNLP | 2023-03 | - |
| ![Star][s143] <br> [**Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions**](https://openaccess.thecvf.com/content/ICCV2023/html/Haque_Instruct-NeRF2NeRF_Editing_3D_Scenes_with_Instructions_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/ayaanzhaque/instruct-nerf2nerf) |
| [**MMC: Multi-modal colorization of images using textual description**](https://doi.org/10.1007/s11760-024-03650-y) <br> | SIVP | 2023-04 | - |
| ![Star](https://img.shields.io/github/stars/changzheng123/L-CAD.svg?style=social&label=Star) <br> [**L-CAD: Language-based Colorization with Any-level Descriptions using Diffusion Priors**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f3bfbd65743e60c685a3845bd61ce15f-Abstract-Conference.html) <br> | NeurIPS | 2023-05 | [Github](https://github.com/changzheng123/L-CAD) |
| [**ColorDiffuser: Video Colorization with Pretrained Text-to-Image Diffusion Models**](https://doi.org/10.1145/3746027.3755761) <br> | ACM MM | 2023-06 | [Project](https://colordiffuser.github.io/) |
| ![Star][s144] <br> [**L-CoIns: Language-Based Colorization With Instance Awareness**](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_L-CoIns_Language-Based_Colorization_With_Instance_Awareness_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/changzheng123/L-CoIns) |
| ![Star][s145] <br> [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://doi.org/10.1109/icra57147.2024.10611694) <br> | ICRA | 2023-07 | [Github](https://github.com/submagr/RIC) |
| ![Star](https://img.shields.io/github/stars/XPixelGroup/DiffBIR.svg?style=social&label=Star) <br> [**DiffBIR: Toward Blind Image Restoration with Generative Diffusion Prior**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7690_ECCV_2024_paper.php) <br> | ECCV | 2023-08 | [Github](https://github.com/XPixelGroup/DiffBIR) |
| [**DiffColor: Toward High Fidelity Text-Guided Image Colorization with Diffusion Models**](https://arxiv.org/abs/2308.01655) <br> | arXiv | 2023-08 | - |
| ![Star](https://img.shields.io/github/stars/yangxy/PASD.svg?style=social&label=Star) <br> [**Pixel-Aware Stable Diffusion for Realistic Image Super-Resolution and Personalized Stylization**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1705_ECCV_2024_paper.php) <br> | ECCV | 2023-08 | [Github](https://github.com/yangxy/PASD) |
| ![Star][s146] <br> [**Uni-paint: A Unified Framework for Multimodal Image Inpainting with Pretrained Diffusion Model**](https://doi.org/10.1145/3581783.3612200) <br> | ACM MM | 2023-10 | [Github](https://github.com/ysy31415/unipaint) |
| ![Star][s49] <br> [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) <br> | ECCV | 2023-11 | [Github](https://github.com/JIA-Lab-research/LLMGA) |
| ![Star][s22] <br> [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/cswry/SeeSR) |
| ![Star][s29] <br> [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/open-mmlab/PowerPaint) |
| [**Diffusing Colors: Image Colorization with Text Guided Diffusion**](https://doi.org/10.1145/3610548.3618180) <br> | SIGGRAPH Asia | 2023-12 | - |
| [**DreamInpainter: Text-Guided Subject-Driven Image Inpainting with Diffusion Models**](https://arxiv.org/abs/2312.03771) <br> | arXiv | 2023-12 | - |
| [**From Text to Pixels: A Context-Aware Semantic Synergy Solution for Infrared and Visible Image Fusion**](https://arxiv.org/abs/2401.00421) <br> | arXiv | 2023-12 | - |
| ![Star][s147] <br> [**HD-Painter: High-Resolution and Prompt-Faithful Text-Guided Image Inpainting with Diffusion Models**](https://iclr.cc/virtual/2025/poster/30867) <br> | ICLR | 2023-12 | [Github](https://github.com/Picsart-AI-Research/HD-Painter) |
| ![Star][s148] <br> [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](https://openreview.net/forum?id=qBTgnk2HAf) <br> | TMLR | 2023-12 | [Github](https://github.com/xvjiarui/IMProv) |
| [**SPIRE: Semantic Prompt-Driven Image Restoration**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5700_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Project](https://chenyangqiqi.github.io/tip) |
| ![Star](https://img.shields.io/github/stars/ErezYosef/Tell-Me-What-You-See.svg?style=social&label=Star) <br> [**Tell me what you see: Text-guided real-world image denoising**](https://doi.org/10.1109/ojsp.2025.3588715) <br> | IEEE OJSP | 2023-12 | [Github](https://github.com/ErezYosef/Tell-Me-What-You-See) |
| ![Star][s149] <br> [**TextFusion: Unveiling the power of textual semantics for controllable image fusion**](https://doi.org/10.1016/j.inffus.2024.102790) <br> | Information Fusion | 2023-12 | [Github](https://github.com/AWCXV/TextFusion) |
| ![Star][s150] <br> [**Upscale-A-Video: Temporal-Consistent Diffusion Model for Real-World Video Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhou_Upscale-A-Video_Temporal-Consistent_Diffusion_Model_for_Real-World_Video_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/sczhou/Upscale-A-Video) |
| [**Controllable Text-to-Image Synthesis for Multi-Modality MR Images**](https://openaccess.thecvf.com/content/WACV2024/html/Kim_Controllable_Text-to-Image_Synthesis_for_Multi-Modality_MR_Images_WACV_2024_paper.html) <br> | WACV | 2024-01 | - |
| ![Star](https://img.shields.io/github/stars/Fanghua-Yu/SUPIR.svg?style=social&label=Star) <br> [**Scaling Up to Excellence: Practicing Model Scaling for Photo-Realistic Image Restoration In the Wild**](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_Scaling_Up_to_Excellence_Practicing_Model_Scaling_for_Photo-Realistic_Image_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/Fanghua-Yu/SUPIR) |
| ![Star](https://img.shields.io/github/stars/ZhexinLiang/Control-Color.svg?style=social&label=Star) <br> [**Control Color: Multimodal Diffusion-Based Interactive Image Colorization**](https://doi.org/10.1007/s11263-025-02549-6) <br> | IJCV | 2024-02 | [Github](https://github.com/ZhexinLiang/Control-Color) |
| ![Star][s151] <br> [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) <br> | ICML | 2024-02 | [Github](https://github.com/Zhaozixiang1228/IF-FILM) |
| ![Star][s152] <br> [**BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3014_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/TencentARC/BrushNet) |
| ![Star][s153] <br> [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://doi.org/10.1609/aaai.v39i10.33203) <br> | AAAI | 2024-03 | [Github](https://github.com/zibojia/COCOCO) |
| [**ESTGN: Enhanced Self-Mined Text Guided Super-Resolution Network for Superior Image Super Resolution**](https://doi.org/10.1109/icassp48485.2024.10448088) <br> | ICASSP | 2024-03 | - |
| ![Star][s154] <br> [**GaussCtrl: Multi-View Consistent Text-Driven 3D Gaussian Splatting Editing**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2153_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/ActiveVisionLab/gaussctrl) |
| ![Star][s155] <br> [**MMGInpainting: Multi-Modality Guided Image Inpainting Based on Diffusion Models**](https://doi.org/10.1109/tmm.2024.3382484) <br> | TMM | 2024-03 | [Github](https://github.com/skipper-zc/MMGInpainting) |
| ![Star](https://img.shields.io/github/stars/KVGandikota/Text-guidedSR.svg?style=social&label=Star) <br> [**Text-guided Explorable Image Super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Gandikota_Text-guided_Explorable_Image_Super-resolution_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/KVGandikota/Text-guidedSR) |
| ![Star][s156] <br> [**XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1755_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/quyp2000/XPSR) |
| ![Star][s157] <br> [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://doi.org/10.1609/aaai.v39i7.32797) <br> | AAAI | 2024-04 | [Github](https://github.com/Sealical/anywhere-multi-agent) |
| ![Star][s158] <br> [**DiffBody: Human Body Image Restoration with Generative Diffusion Prior**](https://doi.org/10.1109/iccp64821.2025.11143829) <br> | ICCP | 2024-04 | [Github](https://github.com/yimingz1218/DiffBody) |
| ![Star][s159] <br> [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) <br> | CVPR | 2024-04 | [Github](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| ![Star][s160] <br> [**PromptFix: You Prompt and We Fix the Photo**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/468c9ec4215e05b6488ac307d377662e-Abstract-Conference.html) <br> | NeurIPS | 2024-05 | [Github](https://github.com/yeates/PromptFix) |
| [**Bimodal text-guided image restoration algorithm**](https://doi.org/10.1145/3687488.3687551) <br> | ICCIR | 2024-06 | - |
| ![Star][s161] <br> [**DaLPSR: Leverage Degradation-Aligned Language Prompt for Real-World Image Super-Resolution**](https://doi.org/10.1016/j.imavis.2026.105978) <br> | IVC | 2024-06 | [Github](https://github.com/puppy210/DaLPSR) |
| ![Star](https://img.shields.io/github/stars/cswry/OSEDiff.svg?style=social&label=Star) <br> [**One-Step Effective Diffusion Network for Real-World Image Super-Resolution**](https://neurips.cc/virtual/2024/poster/95036) <br> | NeurIPS | 2024-06 | [Github](https://github.com/cswry/OSEDiff) |
| [**Universal Image Restoration with Text Prompt Diffusion**](https://mdpi-res.com/d_attachment/sensors/sensors-24-03917/article_deploy/sensors-24-03917.pdf) <br> | Sensors | 2024-06 | - |
| ![Star][s152] <br> [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) <br> | arXiv | 2024-07 | [Github](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| [**LaSe-E2V: Towards Language-guided Semantic-aware Event-to-Video Reconstruction**](https://neurips.cc/virtual/2024/poster/96723) <br> | NeurIPS | 2024-07 | [Project](https://vlislab22.github.io/LaSe-E2V/) |
| ![Star][s162] <br> [**SSP-IR: Semantic and Structure Priors for Diffusion-based Realistic Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3538772) <br> | TCSVT | 2024-07 | [Github](https://github.com/zyhrainbow/SSP-IR) |
| [**Training-Free Large Model Priors for Multiple-in-One Image Restoration**](https://arxiv.org/abs/2407.13181) <br> | arXiv | 2024-07 | - |
| ![Star][s163] <br> [**DAFT-GAN: Dual Affine Transformation Generative Adversarial Network for Text-Guided Image Inpainting**](https://doi.org/10.1145/3664647.3681662) <br> | ACM MM | 2024-08 | [Github](https://github.com/hwidong-kim/DAFT-GAN) |
| ![Star][s164] <br> [**Improving Text-guided Object Inpainting with Semantic Pre-inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6251_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/Nnn-s/CATdiffusion) |
| ![Star][s35] <br> [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/jiaqixuac/WResVLM) |
| ![Star][s165] <br> [**DreamClear: High-Capacity Real-World Image Restoration with Privacy-Safe Dataset Curation**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6452474601429509f3035dc81c233226-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/shallowdream204/DreamClear) |
| ![Star](https://img.shields.io/github/stars/instantX-research/InstantIR.svg?style=social&label=Star) <br> [**InstantIR: Blind Image Restoration with Instant Generative Reference**](https://arxiv.org/abs/2410.06551) <br> | arXiv | 2024-10 | [Github](https://github.com/instantX-research/InstantIR) |
| [**L-C4: Language-based video colorization for creative and consistent color**](https://doi.org/10.1016/j.neucom.2025.132199) <br> | Neurocomputing | 2024-10 | - |
| [**Overcoming False Illusions in Real-World Face Restoration with Multi-Modal Guided Diffusion Model**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ded9f389a6f9fd1ef6151bac4e7a04a-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Project](https://github.com/KD-TAO/MGFR) |
| [**Range-Null Latent Prior-guided Consistency Model for Low Light Image Enhancement**](https://openreview.net/forum?id=Y8i3rF4Umc) <br> | OpenReview | 2024-10 | - |
| ![Star][s166] <br> [**AnyEdit: Mastering Unified High-Quality Image Editing for Any Idea**](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_AnyEdit_Mastering_Unified_High-Quality_Image_Editing_for_Any_Idea_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/ZJU4EmbodiedAI/AnyEdit) |
| ![Star][s167] <br> [**FreeCond: Free Lunch in the Input Conditions of Text-Guided Inpainting**](https://openaccess.thecvf.com/content/WACV2026/html/Hsiao_FreeCond_Free_Lunch_in_the_Input_Conditions_of_Text-Guided_Inpainting_WACV_2026_paper.html) <br> | WACV | 2024-11 | [Github](https://github.com/basiclab/FreeCond) |
| ![Star][s168] <br> [**HoliSDiP: Image Super-Resolution via Holistic Semantics and Diffusion Prior**](https://arxiv.org/abs/2411.18662) <br> | arXiv | 2024-11 | [Github](https://github.com/liyuantsao/HoliSDiP) |
| ![Star][s169] <br> [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://doi.org/10.1109/wacv61041.2025.00592) <br> | WACV | 2024-11 | [Github](https://github.com/cilabuniba/i-dream-my-painting) |
| ![Star][s170] <br> [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://doi.org/10.1609/aaai.v39i6.32651) <br> | AAAI | 2024-11 | [Github](https://github.com/speedster01mct/Image-Regeneration) |
| [**LLV-FSR: Exploiting Large Language-Vision Prior for Face Super-resolution**](https://arxiv.org/abs/2411.09293) <br> | arXiv | 2024-11 | [Project](https://github.com/wcy-cs/LLV-FSR) |
| ![Star][s55] <br> [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/robbyant-research/MagicQuill) |
| [**Multi-modal degradation feature learning for unified image restoration based on contrastive learning**](https://doi.org/10.1016/j.neucom.2024.128955) <br> | Neurocomputing | 2024-11 | - |
| ![Star](https://img.shields.io/github/stars/Microtreei/TSD-SR.svg?style=social&label=Star) <br> [**TSD-SR: One-Step Diffusion with Target Score Distillation for Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Dong_TSD-SR_One-Step_Diffusion_with_Target_Score_Distillation_for_Real-World_Image_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/Microtreei/TSD-SR) |
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) <br> | arXiv | 2024-12 | - |
| ![Star][s171] <br> [**BrushEdit: All-In-One Image Inpainting and Editing**](https://doi.org/10.1109/tpami.2026.3695011) <br> | TPAMI | 2024-12 | [Github](https://github.com/TencentARC/BrushEdit) |
| ![Star][s172] <br> [**CLIP-SR: Collaborative Linguistic and Image Processing for Super-Resolution**](https://doi.org/10.1109/tmm.2025.3618555) <br> | TMM | 2024-12 | [Github](https://github.com/hengliusky/CLIP-SR) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) <br> | arXiv | 2024-12 | - |
| ![Star][s173] <br> [**RAP-SR: RestorAtion Prior Enhancement in Diffusion Models for Realistic Image Super-Resolution**](https://doi.org/10.1609/aaai.v39i7.32832) <br> | AAAI | 2024-12 | [Github](https://github.com/W-JG/RAP-SR) |
| ![Star][s88] <br> [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://doi.org/10.1007/s00371-026-04362-9) <br> | TVC | 2024-12 | [Github](https://github.com/QianfengY/TVI-Derain) |
| ![Star][s9] <br> [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) <br> | ICLR | 2024-12 | [Github](https://github.com/mrluin/UniRestorer) |
| [**Universal Video Face Restoration Method Based on Vision-Language Model**](https://proceedings.mlr.press/v260/xu25a.html) <br> | ACML | 2024-12 | - |
| [**Natural Language Supervision for Low-light Image Enhancement**](https://arxiv.org/abs/2501.06546) <br> | arXiv | 2025-01 | - |
| [**RamIR: Reasoning and action prompting with Mamba for all-in-one image restoration**](https://doi.org/10.1007/s10489-024-06226-y) <br> | Applied Intelligence | 2025-01 | - |
| [**Coarse-to-fine text injecting for realistic image super-resolution**](https://doi.org/10.1016/j.neucom.2025.129591) <br> | Neurocomputing | 2025-02 | - |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) <br> | arXiv | 2025-02 | - |
| ![Star](https://img.shields.io/github/stars/ywxjm/Diff-Dehazer.svg?style=social&label=Star) <br> [**Exploiting Diffusion Prior for Real-World Image Dehazing with Unpaired Training**](https://doi.org/10.1609/aaai.v39i4.32469) <br> | AAAI | 2025-03 | [Github](https://github.com/ywxjm/Diff-Dehazer) |
| [**GenDR: Lighten Generative Detail Restoration**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/061d5d1b7d97117764f205d4e038f9eb-Abstract-Conference.html) <br> | ICLR | 2025-03 | [Project](https://github.com/icandle/GenDR) |
| ![Star][s174] <br> [**Instruct-CLIP: Improving Instruction-Guided Image Editing with Automated Data Refinement Using Contrastive Learning**](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Instruct-CLIP_Improving_Instruction-Guided_Image_Editing_with_Automated_Data_Refinement_Using_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/SherryXTChen/Instruct-CLIP) |
| [**Language-Depth Navigated Thermal and Visible Image Fusion**](https://arxiv.org/abs/2503.08676) <br> | arXiv | 2025-03 | - |
| [**MegaSR: Mining Customized Semantics and Expressive Guidance for Real-World Image Super-Resolution**](https://arxiv.org/abs/2503.08096) <br> | arXiv | 2025-03 | [Project](https://github.com/striveAgain/MegaSR) |
| ![Star][s175] <br> [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://doi.org/10.1007/s11263-025-02409-3) <br> | IJCV | 2025-03 | [Github](https://github.com/zhaolb4080/MTG-Fusion) |
| ![Star][s176] <br> [**Patient-Level Anatomy Meets Scanning-Level Physics: Personalized Federated Low-Dose CT Denoising Empowered by Large Language Model**](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Patient-Level_Anatomy_Meets_Scanning-Level_Physics_Personalized_Federated_Low-Dose_CT_Denoising_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/Zi-YuanYang/SCAN-PhysFed) |
| ![Star][s57] <br> [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/nonwhy/PURE) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://doi.org/10.1109/icassp49660.2025.10889309) <br> | ICASSP | 2025-03 | - |
| [**The Power of Context: How Multimodality Improves Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Mei_The_Power_of_Context_How_Multimodality_Improves_Image_Super-Resolution_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Project](https://mmsr.kfmei.com/) |
| [**CTD-inpainting: Towards the Coherence of Text-driven Inpainting with Blended Diffusion**](https://doi.org/10.1016/j.inffus.2025.103163) <br> | Information Fusion | 2025-04 | - |
| ![Star][s177] <br> [**Distilling Textual Priors From LLM to Efficient Image Fusion**](https://doi.org/10.1109/tcsvt.2025.3626414) <br> | TCSVT | 2025-04 | [Github](https://github.com/Zirconium233/DTPF) |
| ![Star][s178] <br> [**DreamFuse: Adaptive Image Fusion with Diffusion Transformer**](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_DreamFuse_Adaptive_Image_Fusion_with_Diffusion_Transformer_ICCV_2025_paper.html) <br> | ICCV | 2025-04 | [Github](https://github.com/LL3RD/DreamFuse-Code) |
| [**DSPO: Direct Semantic Preference Optimization for Real-World Image Super-Resolution**](https://doi.org/10.1145/3767308.3835421) <br> | ACM MM | 2025-04 | - |
| ![Star][s179] <br> [**Dual Prompting Image Restoration with Diffusion Transformers**](https://openaccess.thecvf.com/content/CVPR2025/html/Kong_Dual_Prompting_Image_Restoration_with_Diffusion_Transformers_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/kongdehong/DPIR) |
| ![Star][s180] <br> [**Enabling Instructional Image Editing with In-Context Generation in Large Scale Diffusion Transformer**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb7b55efe349d67ff3ac244aa1ae49d7-Abstract-Conference.html) <br> | NeurIPS | 2025-04 | [Github](https://github.com/River-Zhang/ICEdit) |
| ![Star][s181] <br> [**Lumina-OmniLV: A Unified Multimodal Framework for General Low-Level Vision**](https://doi.org/10.1007/978-3-032-37041-9_22) <br> | ECCV | 2025-04 | [Github](https://github.com/Andrew0613/Lumina-Omnilv) |
| [**TextSplat: Text-Guided Semantic Fusion for Generalizable Gaussian Splatting**](https://doi.org/10.1145/3746027.3755516) <br> | ACM MM | 2025-04 | - |
| [**Why Compress What You Can Generate? When GPT-4o Generation Ushers in Image Compression Fields**](https://openaccess.thecvf.com/content/ICCV2025W/DRL4Real/html/Gao_Why_Compress_What_You_Can_Generate_When_GPT-4o_Generation_Ushers_ICCVW_2025_paper.html) <br> | ICCVW | 2025-04 | - |
| ![Star][s90] <br> [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) <br> | NeurIPS | 2025-05 | [Github](https://github.com/bryanswkim/Chain-of-Zoom) |
| [**EAM: Enhancing Anything with Diffusion Transformers for Blind Super-Resolution**](https://arxiv.org/abs/2505.05209) <br> | arXiv | 2025-05 | - |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) <br> | arXiv | 2025-05 | - |
| [**One-step diffusion for real-world image super-resolution via degradation removal and text prompts**](https://doi.org/10.1016/j.imavis.2025.105699) <br> | Image and Vision Computing | 2025-05 | - |
| [**TextSR: Diffusion Super-Resolution with Multilingual OCR Guidance**](https://arxiv.org/abs/2505.23119) <br> | arXiv | 2025-05 | - |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://doi.org/10.1145/3731715.3733439) <br> | ICMR | 2025-06 | - |
| [**Taming Stable Diffusion for Computed Tomography Blind Super-Resolution**](https://doi.org/10.1007/978-3-032-07845-2_7) <br> | MICCAI WS | 2025-06 | - |
| ![Star][s182] <br> [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) <br> | ICLR | 2025-06 | [Github](https://github.com/cvlab-kaist/TAIR) |
| ![Star][s92] <br> [**Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html) <br> | NeurIPS | 2025-06 | [Github](https://github.com/mingcv/TADiSR) |
| [**Textual Semantic Guidance for Infrared and Visible Image Fusion**](https://www.ejournal.org.cn/en/article/doi/10.12263/DZXB.20250906/) <br> | Acta Electronica Sinica | 2025-06 | - |
| [**Vision-Language Model Priors-Driven State Space Model for Infrared-Visible Image Fusion**](https://doi.org/10.1109/lsp.2025.3578250) <br> | SPL | 2025-06 | - |
| [**A single image deraining algorithm guided by text generation based on depth information conditions**](https://doi.org/10.1016/j.asoc.2025.113506) <br> | ASOC | 2025-07 | [Project](https://github.com/CV-Rookie/A-single-image-deraining-algorithm-guided-by-text-generation-based-on-depth-information-conditions) |
| ![Star][s183] <br> [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://openaccess.thecvf.com/content/CVPR2026F/html/Sun_Adapting_Large_VLMs_with_Iterative_and_Manual_Instructions_for_Generative_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-07 | [Github](https://github.com/sunxiaoran01/VLM-IMI) |
| ![Star][s184] <br> [**Enhancing infrared-visible image fusion via text-guided adaptive feature integration**](https://doi.org/10.1007/s00530-025-02069-w) <br> | Multimedia Systems | 2025-07 | [Github](https://github.com/VCMHE/TGAF) |
| ![Star](https://img.shields.io/github/stars/Joyies/TVT.svg?style=social&label=Star) <br> [**Fine-structure Preserved Real-world Image Super-resolution via Transfer VAE Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Yi_Fine-structure_Preserved_Real-world_Image_Super-resolution_via_Transfer_VAE_Training_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/Joyies/TVT) |
| ![Star][s185] <br> [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/wangsen99/GEFU) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) <br> | WACV | 2025-07 | - |
| ![Star](https://img.shields.io/github/stars/XPixelGroup/HYPIR.svg?style=social&label=Star) <br> [**Harnessing Diffusion-Yielded Score Priors for Image Restoration**](https://doi.org/10.1145/3763346) <br> | TOG | 2025-07 | [Github](https://github.com/XPixelGroup/HYPIR) |
| ![Star](https://img.shields.io/github/stars/huaqlili/LD-RPS.svg?style=social&label=Star) <br> [**LD-RPS: Zero-Shot Unified Image Restoration via Latent Diffusion Recurrent Posterior Sampling**](https://openaccess.thecvf.com/content/ICCV2025/html/Li_LD-RPS_Zero-Shot_Unified_Image_Restoration_via_Latent_Diffusion_Recurrent_Posterior_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/huaqlili/LD-RPS) |
| [**LLaVA-based semantic feature modulation diffusion model for underwater image enhancement**](https://doi.org/10.1016/j.inffus.2025.103566) <br> | Information Fusion | 2025-07 | - |
| [**UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html) <br> | CVPR | 2025-07 | - |
| ![Star][s186] <br> [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://doi.org/10.1109/tip.2026.3690324) <br> | TIP | 2025-08 | [Github](https://github.com/Feecuin/AWM-Fuse) |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) <br> | arXiv | 2025-08 | - |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) <br> | IJCAI | 2025-08 | - |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) <br> | arXiv | 2025-08 | - |
| [**RDDM: Practicing RAW Domain Diffusion Model for Real-world Image Restoration**](https://arxiv.org/abs/2508.19154) <br> | arXiv | 2025-08 | [Project](https://github.com/YanCHEN-fr/RDDM) |
| ![Star](https://img.shields.io/github/stars/HiDream-ai/VAREdit.svg?style=social&label=Star) <br> [**Visual Autoregressive Modeling for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8a0501a7e57e3669849e0ecf6f1a6295-Abstract-Conference.html) <br> | ICLR | 2025-08 | [Github](https://github.com/HiDream-ai/VAREdit) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) <br> | arXiv | 2025-09 | - |
| ![Star][s187] <br> [**RIS-FUSION: Rethinking Text-Driven Infrared and Visible Image Fusion from the Perspective of Referring Image Segmentation**](https://doi.org/10.1109/icassp55912.2026.11460485) <br> | ICASSP | 2025-09 | [Github](https://github.com/SijuMa2003/RIS-FUSION) |
| [**SEER: Knowledge-driven semantic image restoration with vision-language diffusion alignment**](https://doi.org/10.1016/j.knosys.2025.114464) <br> | Knowledge-Based Systems | 2025-09 | - |
| ![Star][s188] <br> [**Token Painter: Training-Free Text-Guided Image Inpainting via Mask Autoregressive Models**](https://doi.org/10.1609/aaai.v40i7.37456) <br> | AAAI | 2025-09 | [Github](https://github.com/longtaojiang/Token-Painter) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) <br> | Journal of Multimedia Information System | 2025-09 | - |
| [**WaterCycleDiffusion: Visual–textual fusion empowered underwater image enhancement**](https://doi.org/10.1016/j.inffus.2025.103693) <br> | Information Fusion | 2025-09 | - |
| [**Zero-Shot Image Super-Resolution Using Prompt-Driven Vision-Language Foundation Models Without Task-Specific Fine-Tuning**](https://doi.org/10.1007/s11760-026-05140-9) <br> | SIVP | 2025-09 | - |
| ![Star][s189] <br> [**Dynamic VLM-Guided Negative Prompting for Diffusion Models**](https://ailab.kaist.ac.kr/papers/pdfs/NeurIPSWS2025.pdf) <br> | NeurIPSW | 2025-10 | [Github](https://github.com/KAIST-AILab/VL-DNP) |
| ![Star][s190] <br> [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://doi.org/10.1016/j.patcog.2026.115113) <br> | PR | 2025-10 | [Github](https://github.com/yiiizuo/Edit-Your-Interest) |
| [**Extreme Blind Image Restoration via Prompt-Conditioned Information Bottleneck**](https://arxiv.org/abs/2510.00728) <br> | arXiv | 2025-10 | - |
| [**GLYPH-SR: Can We Achieve Both High-Quality Image Super-Resolution and High-Fidelity Text Recovery via VLM-Guided Latent Diffusion Model?**](https://arxiv.org/abs/2510.26339) <br> | arXiv | 2025-10 | - |
| ![Star](https://img.shields.io/github/stars/snap-research/kontinuouskontext.svg?style=social&label=Star) <br> [**Kontinuous Kontext: Continuous Strength Control for Instruction-based Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Parihar_Kontinuous_Kontext_Continuous_Strength_Control_for_Instruction-based_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2025-10 | [Github](https://github.com/snap-research/kontinuouskontext) |
| ![Star][s191] <br> [**Learning an Image Editing Model without Image Editing Pairs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b4995cbd0b7f6a1a366ee65f9c4b02ac-Abstract-Conference.html) <br> | ICLR | 2025-10 | [Github](https://github.com/nupurkmr9/npedit) |
| ![Star][s192] <br> [**One Stone with Two Birds: A Null-Text-Null Frequency-Aware Diffusion Models for Text-Guided Image Inpainting**](https://neurips.cc/virtual/2025/poster/119863) <br> | NeurIPS | 2025-10 | [Github](https://github.com/htyjers/NTN-Diff) |
| [**SRSR: Enhancing Semantic Accuracy in Real-World Image Super-Resolution with Spatially Re-Focused Text-Conditioning**](https://neurips.cc/virtual/2025/poster/115714) <br> | NeurIPS | 2025-10 | - |
| ![Star][s12] <br> [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Github](https://github.com/Roveer/Patch-Based-Adapter) |
| [**Measurement-Constrained Sampling for Text-Prompted Blind Face Restoration**](https://arxiv.org/abs/2511.14213) <br> | arXiv | 2025-11 | - |
| [**Mixture of Ranks with Degradation-Aware Routing for One-Step Real-World Image Super-Resolution**](https://doi.org/10.1609/aaai.v40i6.42469) <br> | AAAI | 2025-11 | - |
| ![Star][s95] <br> [**One-Step Diffusion Transformer for Controllable Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_One-Step_Diffusion_Transformer_for_Controllable_Real-World_Image_Super-Resolution_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/RedMediaTech/ODTSR) |
| ![Star][s65] <br> [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Prompt-Based Consistent Video Colorization**](https://doi.org/10.1007/978-3-032-10185-3_43) <br> | ICIAP | 2025-11 | - |
| [**Semantics and Content Matter: Towards Multi-Prior Hierarchical Mamba for Image Deraining**](https://doi.org/10.1609/aaai.v40i14.38213) <br> | AAAI | 2025-11 | - |
| ![Star][s193] <br> [**SRSplat: Feed-Forward Super-Resolution Gaussian Splatting from Sparse Multi-View Images**](https://doi.org/10.1609/aaai.v40i6.42499) <br> | AAAI | 2025-11 | [Github](https://github.com/XinyuanHu66/SRSplat_Code) |
| ![Star][s66] <br> [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) <br> | arXiv | 2025-11 | [Github](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs) |
| ![Star][s194] <br> [**Text-Guided Channel Perturbation and Pre-Trained Knowledge Integration for Unified Multi-Modality Image Fusion**](https://doi.org/10.1609/aaai.v40i8.37581) <br> | AAAI | 2025-11 | [Github](https://github.com/ixilai/UP-Fusion) |
| ![Star][s195] <br> [**Text-Guided Semantic Alignment Network With Spatial-Frequency Interaction for Infrared-Visible Image Fusion Under Extreme Illumination**](https://doi.org/10.1109/tip.2025.3635048) <br> | TIP | 2025-11 | [Github](https://github.com/WentaoLi-CV/TSANet) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) <br> | arXiv | 2025-11 | - |
| ![Star][s196] <br> [**EditMGT: Unleashing Potentials of Masked Generative Transformers in Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Chow_EditMGT_Unleashing_Potentials_of_Masked_Generative_Transformers_in_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2025-12 | [Github](https://github.com/weichow23/EditMGT) |
| ![Star][s197] <br> [**FreeInpaint: Tuning-free Prompt Alignment and Visual Rationality Enhancement in Image Inpainting**](https://doi.org/10.1609/aaai.v40i6.42420) <br> | AAAI | 2025-12 | [Github](https://github.com/CharlesGong12/FreeInpaint) |
| [**Multi-Grained Text-Guided Image Fusion for Multi-Exposure and Multi-Focus Scenarios**](https://openaccess.thecvf.com/content/WACV2026/html/Tang_Multi-Grained_Text-Guided_Image_Fusion_for_Multi-Exposure_and_Multi-Focus_Scenarios_WACV_2026_paper.html) <br> | WACV | 2025-12 | - |
| [**Progressive Image Restoration via Text-Conditioned Video Generation**](https://doi.org/10.1109/icnc68183.2026.11416844) <br> | ICNC | 2025-12 | - |
| ![Star][s198] <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| ![Star][s199] <br> [**Towards Unified Semantic and Controllable Image Fusion: A Diffusion Transformer Approach**](https://doi.org/10.1109/tpami.2025.3642842) <br> | TPAMI | 2025-12 | [Github](https://github.com/Henry-Lee-real/DiTFuse) |
| ![Star][s200] <br> [**Unified Diffusion Transformer for High-fidelity Text-Aware Image Restoration**](https://arxiv.org/abs/2512.08922) <br> | arXiv | 2025-12 | [Github](https://github.com/cvlab-kaist/UniT) |
| [**Vision-Language Model Guided Image Restoration**](https://doi.org/10.1016/j.imavis.2026.106091) <br> | IVC | 2025-12 | - |
| [**TEXTS-Diff: Texts-Aware Diffusion Model for Real-World Text Image Super-Resolution**](https://doi.org/10.1109/icassp55912.2026.11460382) <br> | ICASSP | 2026-01 | - |
| ![Star](https://img.shields.io/github/stars/songshuaitian/ADeT-Net.svg?style=social&label=Star) <br> [**Adaptive Dynamic Dehazing via Instruction-Driven and Task-Feedback Closed-Loop Optimization for Diverse Downstream Task Adaptation**](https://doi.org/10.1609/aaai.v40i15.38287) <br> | AAAI | 2026-02 | [Github](https://github.com/songshuaitian/ADeT-Net) |
| ![Star][s26] <br> [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://doi.org/10.1109/tip.2026.3671639) <br> | TIP | 2026-02 | [Github](https://github.com/nathan66666/DACESR) |
| [**Tiled Prompts: Overcoming Prompt Misguidance in Image and Video Super-Resolution**](https://eccv.ecva.net/virtual/2026/poster/4355) <br> | ECCV | 2026-02 | [Project](https://bryanswkim.github.io/tiled-prompts/) |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://doi.org/10.1609/aaai.v40i15.38261) <br> | AAAI | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| ![Star][s201] <br> [**Diff-MEF: Cross-Modal Diffusion Framework With Text Prompts and Semantic Perception for Multi-Exposure Image Fusion**](https://doi.org/10.1109/tip.2026.3674682) <br> | TIP | 2026-03 | [Github](https://github.com/hanna-xu/Diff-MEF) |
| ![Star][s202] <br> [**Disentangled Textual Priors for Diffusion-based Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Disentangled_Textual_Priors_for_Diffusion-based_Image_Super-Resolution_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/JL6666JL/DTPSR) |
| [**Empowering Semantic-Sensitive Underwater Image Enhancement with VLM**](https://doi.org/10.1609/aaai.v40i5.37376) <br> | AAAI | 2026-03 | - |
| ![Star][s203] <br> [**QUSR: Quality-Aware and Uncertainty-Guided Image Super-Resolution Diffusion Model**](https://doi.org/10.1109/icassp55912.2026.11463743) <br> | ICASSP | 2026-03 | [Github](https://github.com/oTvTog/QUSR) |
| [**Semantic Prior Embedding for Language-Guided Medical Image Reconstruction Quality Enhancement**](https://doi.org/10.1145/3809986.3810128) <br> | BIC | 2026-03 | - |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://doi.org/10.1016/j.sigpro.2026.110590) <br> | Signal Processing | 2026-03 | - |
| ![Star][s204] <br> [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) <br> | arXiv | 2026-04 | [Github](https://github.com/yc-cui/LLaRS) |
| ![Star][s205] <br> [**GenSmoke-GS: A Multi-Stage Method for Novel View Synthesis from Smoke-Degraded Images Using a Generative Model**](https://arxiv.org/abs/2604.03039) <br> | arXiv | 2026-04 | [Github](https://github.com/plbbl/GenSmoke-GS) |
| ![Star][s206] <br> [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) <br> | arXiv | 2026-04 | [Github](https://github.com/KlingAIResearch/ATR) |
| [**RIRF: Reasoning Image Restoration Framework**](https://arxiv.org/abs/2604.09511) <br> | arXiv | 2026-04 | - |
| ![Star][s207] <br> [**Fusion in Your Way: Aligning Image Fusion with Heterogeneous Demands via Direct Preference Optimization**](https://openaccess.thecvf.com/content/CVPR2026/html/Su_Fusion_in_Your_Way_Aligning_Image_Fusion_with_Heterogeneous_Demands_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/suweijian1996/DPOFusion) |
| ![Star][s208] <br> [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) <br> | arXiv | 2026-05 | [Github](https://github.com/PolyU-VCLab/GGT-100K) |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://link.springer.com/article/10.1007/s10462-026-11602-w) <br> | AIR | 2026-06 | - |
| [**Multimodal Image Colorization: Quantifying the Impact of Text-Conditioned Guidance on Grayscale-to-Color Translation**](https://arxiv.org/abs/2606.20722) <br> | arXiv | 2026-06 | - |
| ![Star][s209] <br> [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://doi.org/10.5244/c.40.175) <br> | BMVC | 2026-06 | [Github](https://github.com/batuhanntosun/RG-FVR) |
| ![Star](https://img.shields.io/github/stars/Tele-AI/TeleStyleV2.svg?style=social&label=Star) <br> [**TeleStyle V2: Beyond Content-Preserving Style Transfer with Self-Distillation and Distribution-Matching-Distillation**](https://arxiv.org/abs/2606.20709) <br> | arXiv | 2026-06 | [Github](https://github.com/Tele-AI/TeleStyleV2) |
| ![Star][s210] <br> [**Text-Driven Fusion for Infrared and Visible Images: Achieving Image Scene Adaptation on Hyperbolic Space**](https://icml.cc/virtual/2026/poster/62712) <br> | ICML | 2026-06 | [Github](https://github.com/Shaoyun2023/TEDFusion) |
| ![Star][s105] <br> [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://doi.org/10.1109/jiot.2026.3711070) <br> | IoT-J | 2026-07 | [Github](https://github.com/liujianpu/PTFuse) |
| [**Stage-Aware Robust Multimodal Prior Guidance for Diffusion-Based Image Super-Resolution**](https://www.mdpi.com/2079-9292/15/14/3059) <br> | Electronics | 2026-07 | - |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) <br> | arXiv | 2026-08 | - |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://openreview.net/forum?id=U8oZPCQSm3) <br> | ECCV WS (LoViF) | 2026-08 | - |
| ![Star][s211] <br> [**OmniVR: Audio-Video Conditional Generation for Archival Footage Restoration**](https://arxiv.org/abs/2608.04224) <br> | arXiv | 2026-08 | [Github](https://github.com/xin1u/OminiVR) |
| [**Preserve More Details: Mitigating Content Drift in Real-World Image Super-Resolution**](https://doi.org/10.1145/3767308.3835295) <br> | ACM MM | 2026-08 | - |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) <br> | arXiv | 2026-08 | - |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) <br> | arXiv | 2026-08 | - |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) <br> | arXiv | 2026-08 | - |
| ![Star][s212] <br> [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://doi.org/10.1007/978-3-032-37490-5_32) <br> | ECCV | 2026-09 | [Github](https://github.com/DragonisCV/EyeControl) |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://doi.org/10.55092/aias20260008) <br> | AIAS | 2026-09 | - |
| [**Paint Anything: Toward Any-Color Controllable Image Generation and Editing**](https://neurips.cc/virtual/2026/poster/149500) <br> | NeurIPS | 2026-09 | - |
| [**An Efficient Training Paradigm for Image Restoration via Improved Fréchet Loss**](https://arxiv.org/abs/2611.20805) <br> | arXiv | 2026-11 | - |
| [**Beyond Resemblance: Image Fusion Reimagined**](https://arxiv.org/abs/2611.25453) <br> | arXiv | 2026-11 | - |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) <br> | arXiv | 2026-11 | - |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) <br> | arXiv | 2026-11 | - |
| [**DetailScale-SR: Decoupling Restoration and Continuous Detail Control for Real-World Super-Resolution**](https://arxiv.org/abs/2611.24212) <br> | arXiv | 2026-11 | [Project](https://modelscope.cn/models/DiffSynth-Studio/Qwen-Image-2.1-SR) |
| [**ProtoFusion: Protocol-Guided Prompt Refinement for Generative Infrared and Visible Image Fusion**](https://arxiv.org/abs/2611.02877) <br> | arXiv | 2026-11 | [Project](https://erfect2020.github.io/ProtoFusion/) |
| ![Star][s213] <br> [**Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning**](https://neurips.cc/virtual/2026/poster/150742) <br> | NeurIPS | 2026-11 | [Github](https://github.com/jasonleex1995/TAISR_needs_Reasoning) |
| [**Single Image Super-Resolution via Semantic Prompt and Cross-Modal Training on Content Area**](https://arxiv.org/abs/2611.12025) <br> | arXiv | 2026-11 | - |
| [**Text-Guided Semantic Gating Network Incorporated with Degradation Mask for Infrared-Visible Image Fusion**](https://doi.org/10.1007/978-981-92-7192-4_4) <br> | ICIG | 2026-11 | - |
| [**ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation**](https://arxiv.org/abs/2612.18421) <br> | arXiv | 2026-12 | - |
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) <br> | arXiv | 2026-12 | - |
| [**EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement**](https://arxiv.org/abs/2612.16763) <br> | arXiv | 2026-12 | - |
| ![Star][s214] <br> [**HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration**](https://neurips.cc/virtual/2026/poster/155031) <br> | NeurIPS | 2026-12 | [Github](https://github.com/SamsungLabs/HalluciText) |
| [**SlideIt: Translating Generative Visual Intent into Parametric Structure-Preserving Photo Editing**](https://arxiv.org/abs/2612.09990) <br> | arXiv | 2026-12 | - |

##### <a id="212-embedding-and-feature-conditioning">2.1.2 Embedding and feature conditioning</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/zhaominyiz/C3-STISR.svg?style=social&label=Star) <br> [**C3-STISR: Scene Text Image Super-resolution with Triple Clues**](https://www.ijcai.org/proceedings/2022/238) <br> | IJCAI | 2022-04 | [Github](https://github.com/zhaominyiz/C3-STISR) |
| [**Improving Cross-modal Alignment for Text-Guided Image Inpainting**](https://aclanthology.org/2023.eacl-main.250/) <br> | EACL | 2023-01 | - |
| ![Star][s142] <br> [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://doi.org/10.1109/TVCG.2025.3550844) <br> | TVCG | 2023-02 | [Github](https://github.com/yunpeng1998/TextIR) |
| [**Exploring the Application of Large-Scale Pre-Trained Models on Adverse Weather Removal**](https://doi.org/10.1109/TIP.2024.3368961) <br> | TIP | 2023-06 | - |
| [**Guiding Instruction-based Image Editing via Multimodal Large Language Models**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f0e91b1314fa5eabf1d7ef6d1561ecec-Abstract-Conference.html) <br> | ICLR | 2023-09 | [Project](https://mllm-ie.github.io) |
| ![Star][s21] <br> [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) <br> | ICLR | 2023-10 | [Github](https://github.com/Algolzw/daclip-uir) |
| [**CoSeR: Bridging image and language for cognitive super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_CoSeR_Bridging_Image_and_Language_for_Cognitive_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Project](https://github.com/VINHYU/CoSeR) |
| ![Star][s22] <br> [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/cswry/SeeSR) |
| ![Star][s108] <br> [**Improving Image Restoration through Removing Degradations in Textual Representations**](https://openaccess.thecvf.com/content/CVPR2024/html/Lin_Improving_Image_Restoration_through_Removing_Degradations_in_Textual_Representations_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/mrluin/TextualDegRemoval) |
| ![Star][s84] <br> [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/hhb072/MPerceiver-Code) |
| [**Scene text image super-resolution via textual reasoning and multiscale cross-convolution**](https://doi.org/10.1007/s10489-023-05251-7) <br> | Applied Intelligence | 2024-01 | - |
| ![Star][s52] <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| ![Star](https://img.shields.io/github/stars/xiaogang00/pretrain_model_boost_restoration.svg?style=social&label=Star) <br> [**Boosting Image Restoration via Priors from Pre-trained Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Xu_Boosting_Image_Restoration_via_Priors_from_Pre-trained_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/xiaogang00/pretrain_model_boost_restoration) |
| ![Star][s112] <br> [**Transfer CLIP for Generalizable Image Denoising**](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Transfer_CLIP_for_Generalizable_Image_Denoising_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/alwaysuu/CLIPDenoising) |
| ![Star][s21] <br> [**Photo-Realistic Image Restoration in the Wild with Controlled Vision-Language Models**](https://doi.org/10.1109/cvprw63382.2024.00658) <br> | CVPRW | 2024-04 | [Github](https://github.com/Algolzw/daclip-uir) |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) <br> | CVPR | 2024-06 | - |
| [**Lightweight Super-Resolution for Chinese Scene Images Incorporating Textual Semantic Priors**](https://doi.org/10.1109/ijcnn60899.2024.10650955) <br> | IJCNN | 2024-06 | - |
| [**CLII: Visual-Text Inpainting via Cross-Modal Predictive Interaction**](https://arxiv.org/abs/2407.16204) <br> | arXiv | 2024-07 | - |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3629686) <br> | TCSVT | 2024-07 | - |
| ![Star][s162] <br> [**SSP-IR: Semantic and Structure Priors for Diffusion-based Realistic Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3538772) <br> | TCSVT | 2024-07 | [Github](https://github.com/zyhrainbow/SSP-IR) |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://doi.org/10.1109/trpms.2025.3628646) <br> | TRPMS | 2024-08 | - |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://doi.org/10.1109/tmm.2025.3535316) <br> | TMM | 2024-11 | - |
| ![Star][s172] <br> [**CLIP-SR: Collaborative Linguistic and Image Processing for Super-Resolution**](https://doi.org/10.1109/tmm.2025.3618555) <br> | TMM | 2024-12 | [Github](https://github.com/hengliusky/CLIP-SR) |
| [**Leveraging Language-Aligned Visual Knowledge for Remote Sensing Image Spectral Super-Resolution**](https://doi.org/10.1109/whispers65427.2024.10876515) <br> | WHISPERS | 2024-12 | [Project](https://github.com/Mr-Bamboo/LAVER) |
| [**MGFusion: a multimodal large language model-guided information perception for infrared and visible image fusion**](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2024.1521603/full) <br> | Front. Neurorobot. | 2024-12 | - |
| ![Star][s88] <br> [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://doi.org/10.1007/s00371-026-04362-9) <br> | TVC | 2024-12 | [Github](https://github.com/QianfengY/TVI-Derain) |
| [**Semantic-Aware Guidance for Blind Super-Resolution of Remote Sensing Images**](https://doi.org/10.1109/lgrs.2025.3534824) <br> | GRSL | 2025-01 | - |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) <br> | arXiv | 2025-03 | - |
| [**CLIP-RestoreX: Restore Image Structure and Perception in Exposure Correction**](https://doi.org/10.1609/aaai.v39i4.32392) <br> | AAAI | 2025-03 | [Project](https://github.com/HXDreamChaser/CLIP-RestoreX) |
| [**MegaSR: Mining Customized Semantics and Expressive Guidance for Real-World Image Super-Resolution**](https://arxiv.org/abs/2503.08096) <br> | arXiv | 2025-03 | [Project](https://github.com/striveAgain/MegaSR) |
| ![Star][s114] <br> [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://doi.org/10.1109/tip.2025.3627860) <br> | TIP | 2025-03 | [Github](https://github.com/RongxinL/CyclicPrompt) |
| [**UniCoRN: Latent Diffusion-based Unified Controllable Image Restoration Network across Multiple Degradations**](https://openaccess.thecvf.com/content/WACV2026/html/Mandal_UniCoRN_Latent_Diffusion-based_Unified_Controllable_Image_Restoration_Network_across_Multiple_WACV_2026_paper.html) <br> | WACV | 2025-03 | [Project](https://github.com/unc-vcail/unicorn) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | - |
| [**Controlling vision-language model for enhancing image restoration**](https://doi.org/10.1016/j.imavis.2025.105538) <br> | IVC | 2025-04 | - |
| ![Star][s179] <br> [**Dual Prompting Image Restoration with Diffusion Transformers**](https://openaccess.thecvf.com/content/CVPR2025/html/Kong_Dual_Prompting_Image_Restoration_with_Diffusion_Transformers_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/kongdehong/DPIR) |
| [**TextSplat: Text-Guided Semantic Fusion for Generalizable Gaussian Splatting**](https://doi.org/10.1145/3746027.3755516) <br> | ACM MM | 2025-04 | - |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://doi.org/10.1109/icme59968.2025.11209564) <br> | ICME | 2025-04 | - |
| [**A Preliminary Study on GPT-Image Generation Model for Image Restoration**](https://doi.org/10.1109/ICME66108.2026.11791466) <br> | ICME | 2025-05 | [Project](https://github.com/noxsine/GPT_Restoration) |
| [**CLIP-aware Domain-Adaptive Super-Resolution**](https://link.springer.com/article/10.1007/s00530-025-01849-8) <br> | Multimedia Systems | 2025-05 | - |
| ![Star][s115] <br> [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) <br> | NeurIPS | 2025-05 | [Github](https://github.com/PKU-YuanGroup/ImgEdit) |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) <br> | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) <br> | arXiv | 2025-05 | - |
| ![Star][s91] <br> [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://doi.org/10.1109/tgrs.2025.3612420) <br> | TGRS | 2025-05 | [Github](https://github.com/Mr-Bamboo/SeG-SR) |
| ![Star][s215] <br> [**M2Restore: Mixture-of-Experts-based Mamba-CNN Fusion Framework for All-in-One Image Restoration**](https://doi.org/10.1109/tip.2025.3638662) <br> | TIP | 2025-06 | [Github](https://github.com/yz-wang/M2Restore) |
| ![Star][s185] <br> [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/wangsen99/GEFU) |
| ![Star][s216] <br> [**HVI-CIDNet+: Beyond Extreme Darkness for Low-Light Image Enhancement**](https://doi.org/10.1109/tcsvt.2026.3710237) <br> | TCSVT | 2025-07 | [Github](https://github.com/Fediory/HVI-CIDNet) |
| ![Star][s217] <br> [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://doi.org/10.1109/trpms.2025.3638141) <br> | TRPMS | 2025-07 | [Github](https://github.com/hao1635/LangMamba) |
| ![Star](https://img.shields.io/github/stars/albrateanu/ModalFormer.svg?style=social&label=Star) <br> [**ModalFormer: Multimodal Transformer for Low-Light Image Enhancement**](https://www.mdpi.com/2313-433X/12/11/566) <br> | Journal of Imaging | 2025-07 | [Github](https://github.com/albrateanu/ModalFormer) |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) <br> | IJCAI | 2025-08 | - |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) <br> | Scientific Reports | 2025-08 | - |
| [**TPWGAN: Wavelet-aware text prior guided super-resolution for scene text images**](https://doi.org/10.1016/j.imavis.2025.105707) <br> | Image and Vision Computing | 2025-08 | - |
| [**VLM-Augmented Degradation Modeling for Image Restoration Under Adverse Weather Conditions**](https://doi.org/10.1109/icac65379.2025.11196306) <br> | ICAC | 2025-08 | - |
| ![Star](https://img.shields.io/github/stars/sunwoocho/SRDD.svg?style=social&label=Star) <br> [**Dataset Distillation for Super-Resolution without Class Labels and Pre-trained Models**](https://doi.org/10.1109/lsp.2025.3611694) <br> | SPL | 2025-09 | [Github](https://github.com/sunwoocho/SRDD) |
| ![Star][s116] <br> [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://doi.org/10.1109/access.2025.3604810) <br> | IEEE Access | 2025-09 | [Github](https://github.com/mskimS2/GuideCAD) |
| ![Star][s117] <br> [**LucidFlux: Caption-Free Universal Image Restoration via a Large-Scale Diffusion Transformer**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8ac80f6cdd1fffc43a4ba4ba49f40186-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/W2GenAI-Lab/LucidFlux) |
| [**Query-Kontext: An Unified Multimodal Model for Image Generation and Editing**](https://eccv.ecva.net/virtual/2026/poster/3482) <br> | ECCV | 2025-09 | - |
| [**Zero-Shot Image Super-Resolution Using Prompt-Driven Vision-Language Foundation Models Without Task-Specific Fine-Tuning**](https://doi.org/10.1007/s11760-026-05140-9) <br> | SIVP | 2025-09 | - |
| ![Star][s218] <br> [**A structural information-guided cross-modal method for damaged inscription inpainting via vision-language models**](https://doi.org/10.1038/s40494-025-02059-1) <br> | npj Heritage Science | 2025-10 | [Github](https://github.com/liuyunjing0306/CINet) |
| ![Star](https://img.shields.io/github/stars/realChengboYU/CMDiff.svg?style=social&label=Star) <br> [**CMDiff: Clip-guided multi-dimension mamba diffusion model for low light image enhancement**](https://doi.org/10.1016/j.imavis.2025.105787) <br> | Image and Vision Computing | 2025-10 | [Github](https://github.com/realChengboYU/CMDiff) |
| ![Star][s219] <br> [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://doi.org/10.1609/aaai.v40i8.37548) <br> | AAAI | 2025-11 | [Github](https://github.com/doudou845133/MdaIF) |
| ![Star][s198] <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| [**Vision-Language Model Guided Image Restoration**](https://doi.org/10.1016/j.imavis.2026.106091) <br> | IVC | 2025-12 | - |
| ![Star][s220] <br> [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://doi.org/10.1609/aaai.v40i15.38284) <br> | AAAI | 2026-01 | [Github](https://github.com/House-yuyu/ClearAIR) |
| [**SCENE: Semantic-aware Codec Enhancement with Neural Embeddings**](https://doi.org/10.1109/ICASSP55912.2026.11460563) <br> | ICASSP | 2026-01 | - |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) <br> | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| ![Star][s26] <br> [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://doi.org/10.1109/tip.2026.3671639) <br> | TIP | 2026-02 | [Github](https://github.com/nathan66666/DACESR) |
| ![Star][s221] <br> [**OmniColor: A Unified Framework for Multi-modal Lineart Colorization**](https://eccv.ecva.net/virtual/2026/poster/4348) <br> | ECCV | 2026-03 | [Github](https://github.com/zhangxulu1996/OmniColor) |
| [**Semantic Prior Embedding for Language-Guided Medical Image Reconstruction Quality Enhancement**](https://doi.org/10.1145/3809986.3810128) <br> | BIC | 2026-03 | - |
| [**Enhancing Single-Image Facial Demorphing using Multimodal Large Language Models**](https://arxiv.org/abs/2605.25442) <br> | arXiv | 2026-05 | [HuggingFace](https://huggingface.co/nitishshukla/demorphing_model_weights) |
| ![Star](https://img.shields.io/github/stars/jd-opensource/JoyAI-Image.svg?style=social&label=Star) <br> [**JoyAI-Image: Awaking Spatial Intelligence in Unified Multimodal Understanding and Generation**](https://arxiv.org/abs/2605.04128) <br> | arXiv | 2026-05 | [Github](https://github.com/jd-opensource/JoyAI-Image) |
| [**Leveraging Multimodal Large Language Models for All-in-One Image Restoration via a Mixture of Frequency Experts**](https://arxiv.org/abs/2605.11444) <br> | arXiv | 2026-05 | - |
| ![Star][s121] <br> [**CMDiff: Cross Modality Guidance for Guided Thermal Super-Resolution with Diffusion Models**](https://doi.org/10.1109/ijcnn69854.2026.11728971) <br> | IJCNN | 2026-06 | [Github](https://github.com/xjcong404/CMDiff) |
| [**CogSENet: Blind Image Deblurring with Blur-Conditioned Semantic Routing and Explicit Frequency Fusion**](https://eccv.ecva.net/virtual/2026/poster/3247) <br> | ECCV | 2026-06 | - |
| ![Star][s222] <br> [**Inverting the Streaming-Diffusion Bottleneck: Video-Rate MLLM-Conditioned Edit Diffusion on a Consumer GPU**](https://arxiv.org/abs/2606.05981) <br> | arXiv | 2026-06 | [Github](https://github.com/otanl/dreamlite-stream) |
| ![Star][s209] <br> [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://doi.org/10.5244/c.40.175) <br> | BMVC | 2026-06 | [Github](https://github.com/batuhanntosun/RG-FVR) |
| ![Star][s45] <br> [**Simon-SR: Spatially Adaptive Modulation and Visual Prompt Adaptation for Text-Reinforced Super-Resolution**](https://arxiv.org/abs/2607.09351) <br> | arXiv | 2026-07 | [Github](https://github.com/CHT05017/ICAIS26-SimonSR) |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) <br> | arXiv | 2026-08 | - |
| ![Star][s123] <br> [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) <br> | arXiv | 2026-08 | [Github](https://github.com/Cad-Kernel/MIRAGE-CAD) |
| ![Star][s106] <br> [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) <br> | ACCV | 2026-09 | [Github](https://github.com/suleymanaslan/imir) |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) <br> | arXiv | 2026-10 | - |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) <br> | ECCVW | 2026-10 | - |
| [**CrossPair: Unlocking Generalist Visual Transformation Learning in Image Editors**](https://arxiv.org/abs/2610.34333) <br> | arXiv | 2026-10 | - |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) <br> | WACV | 2026-10 | - |
| [**FreeDeshadow: Shadow Removal for User-Specified Objects With Multimodal Prompts**](https://arxiv.org/abs/2611.14608) <br> | arXiv | 2026-11 | [Project](https://wzlwlm13.github.io/FreeDeshadow) |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) <br> | arXiv | 2026-11 | - |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) <br> | arXiv | 2026-11 | - |
| ![Star][s223] <br> [**Omni-H3-Image: Constrained Foundation Priors Usher in a New Era of All-in-One Blind Image Restoration**](https://arxiv.org/abs/2611.28836) <br> | arXiv | 2026-11 | [Github](https://github.com/RedRoman/Omni-H3) |
| [**TDD: Target-Discrepancy Distillation for Underwater Image Enhancement**](https://arxiv.org/abs/2611.32467) <br> | arXiv | 2026-11 | - |
| [**Behavior-Aligned Embodied Visual Restoration for Vision-Language-Action Models in Smoke-Obscured Environments**](https://arxiv.org/abs/2612.10315) <br> | arXiv | 2026-12 | [Project](https://github.com/QianfengY/SmokeVLA) |
| [**Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering**](https://arxiv.org/abs/2612.14084) <br> | arXiv | 2026-12 | [Project](https://xupaya.github.io/dragent/) |
| [**Looped Conditioning for Generative Image Restoration**](https://arxiv.org/abs/2612.10918) <br> | arXiv | 2026-12 | - |
| [**Privileged Semantic Information Bottleneck for Efficient Low-Light Image Enhancement**](https://arxiv.org/abs/2612.19553) <br> | AAAI | 2026-12 | - |

##### <a id="213-region-and-subject-awareness">2.1.3 Region and subject awareness</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s140] <br> [**UniColor: A Unified Framework for Multi-Modal Colorization with Transformer**](https://doi.org/10.1145/3550454.3555471) <br> | TOG | 2022-09 | [Github](https://github.com/luckyhzt/unicolor) |
| [**SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_SmartBrush_Text_and_Shape_Guided_Object_Inpainting_With_Diffusion_Model_CVPR_2023_paper.html) <br> | CVPR | 2022-12 | - |
| ![Star][s141] <br> [**Text-Guided Mask-Free Local Image Retouching**](https://doi.org/10.1109/icme55011.2023.00473) <br> | ICME | 2022-12 | [Github](https://github.com/ZerunLiu/Text-Guided-Mask-Free-Local-Image-Retouching) |
| ![Star][s224] <br> [**Inst-Inpaint: Instructing to Remove Objects with Diffusion Models**](https://doi.org/10.1007/s11263-026-03110-9) <br> | IJCV | 2023-04 | [Github](https://github.com/abyildirim/inst-inpaint) |
| [**MMC: Multi-modal colorization of images using textual description**](https://doi.org/10.1007/s11760-024-03650-y) <br> | SIVP | 2023-04 | - |
| ![Star][s225] <br> [**InNeRF360: Text-Guided 3D-Consistent Object Inpainting on 360-degree Neural Radiance Fields**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InNeRF360_Text-Guided_3D-Consistent_Object_Inpainting_on_360-degree_Neural_Radiance_Fields_CVPR_2024_paper.html) <br> | CVPR | 2023-05 | [Github](https://github.com/IVRL/InNeRF360) |
| ![Star][s144] <br> [**L-CoIns: Language-Based Colorization With Instance Awareness**](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_L-CoIns_Language-Based_Colorization_With_Instance_Awareness_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/changzheng123/L-CoIns) |
| [**Magicremover: Tuning-free Text-guided Image inpainting with Diffusion Models**](https://arxiv.org/abs/2310.02848) <br> | arXiv | 2023-10 | [Project](https://github.com/exisas/Magicremover) |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) <br> | arXiv | 2023-11 | - |
| ![Star][s226] <br> [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](https://arxiv.org/abs/2311.00571) <br> | arXiv | 2023-11 | [Github](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo) |
| ![Star][s29] <br> [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/open-mmlab/PowerPaint) |
| [**Diffusing Colors: Image Colorization with Text Guided Diffusion**](https://doi.org/10.1145/3610548.3618180) <br> | SIGGRAPH Asia | 2023-12 | - |
| [**DreamInpainter: Text-Guided Subject-Driven Image Inpainting with Diffusion Models**](https://arxiv.org/abs/2312.03771) <br> | arXiv | 2023-12 | - |
| ![Star][s52] <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| ![Star][s153] <br> [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://doi.org/10.1609/aaai.v39i10.33203) <br> | AAAI | 2024-03 | [Github](https://github.com/zibojia/COCOCO) |
| ![Star][s157] <br> [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://doi.org/10.1609/aaai.v39i7.32797) <br> | AAAI | 2024-04 | [Github](https://github.com/Sealical/anywhere-multi-agent) |
| ![Star][s158] <br> [**DiffBody: Human Body Image Restoration with Generative Diffusion Prior**](https://doi.org/10.1109/iccp64821.2025.11143829) <br> | ICCP | 2024-04 | [Github](https://github.com/yimingz1218/DiffBody) |
| ![Star][s159] <br> [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) <br> | CVPR | 2024-04 | [Github](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**Bimodal text-guided image restoration algorithm**](https://doi.org/10.1145/3687488.3687551) <br> | ICCIR | 2024-06 | - |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) <br> | CVPR | 2024-06 | - |
| ![Star][s227] <br> [**HazeCLIP: Towards Language Guided Real-World Image Dehazing**](https://doi.org/10.1109/icassp49660.2025.10889509) <br> | ICASSP | 2024-07 | [Github](https://github.com/Troivyn/HazeCLIP) |
| ![Star][s152] <br> [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) <br> | arXiv | 2024-07 | [Github](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| ![Star][s164] <br> [**Improving Text-guided Object Inpainting with Semantic Pre-inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6251_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/Nnn-s/CATdiffusion) |
| [**LLMCO4MR: LLMs-Aided Neural Combinatorial Optimization for Ancient Manuscript Restoration from Fragments with Case Studies on Dunhuang**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9585_ECCV_2024_paper.php) <br> | ECCV | 2024-10 | - |
| [**Overcoming False Illusions in Real-World Face Restoration with Multi-Modal Guided Diffusion Model**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ded9f389a6f9fd1ef6151bac4e7a04a-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Project](https://github.com/KD-TAO/MGFR) |
| ![Star][s228] <br> [**Text-DiFuse: An interactive multi-modal image fusion framework based on text-modulated diffusion model**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45e409b46bebd648e9041a628a1a9964-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/Leiii-Cao/Text-DiFuse) |
| ![Star][s54] <br> [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/SkyworkAI/Vitron) |
| ![Star][s168] <br> [**HoliSDiP: Image Super-Resolution via Holistic Semantics and Diffusion Prior**](https://arxiv.org/abs/2411.18662) <br> | arXiv | 2024-11 | [Github](https://github.com/liyuantsao/HoliSDiP) |
| ![Star][s169] <br> [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://doi.org/10.1109/wacv61041.2025.00592) <br> | WACV | 2024-11 | [Github](https://github.com/cilabuniba/i-dream-my-painting) |
| [**LLV-FSR: Exploiting Large Language-Vision Prior for Face Super-resolution**](https://arxiv.org/abs/2411.09293) <br> | arXiv | 2024-11 | [Project](https://github.com/wcy-cs/LLV-FSR) |
| ![Star][s55] <br> [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/robbyant-research/MagicQuill) |
| ![Star][s171] <br> [**BrushEdit: All-In-One Image Inpainting and Editing**](https://doi.org/10.1109/tpami.2026.3695011) <br> | TPAMI | 2024-12 | [Github](https://github.com/TencentARC/BrushEdit) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) <br> | arXiv | 2024-12 | - |
| [**Natural Language Supervision for Low-light Image Enhancement**](https://arxiv.org/abs/2501.06546) <br> | arXiv | 2025-01 | - |
| [**TSCnet: A Text-driven Semantic-level Controllable Framework for Customized Low-Light Image Enhancement**](https://doi.org/10.1016/j.neucom.2025.129509) <br> | Neurocomputing | 2025-01 | [Project](https://miaorain.github.io/lowlight09.github.io/) |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) <br> | arXiv | 2025-02 | - |
| ![Star][s229] <br> [**InstructRestore: Region-Customized Image Restoration with Human Instructions**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3fb97beb678a1c46bf25f40b3a8c6f98-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/shuaizhengliu/InstructRestore) |
| [**Prompt-Guided Region-Adaptive Enhancement for Aesthetic Low-Light Imaging**](https://doi.org/10.1007/978-981-95-5702-8_37) <br> | PRCV | 2025-03 | - |
| [**The Power of Context: How Multimodality Improves Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Mei_The_Power_of_Context_How_Multimodality_Improves_Image_Super-Resolution_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Project](https://mmsr.kfmei.com/) |
| [**DSPO: Direct Semantic Preference Optimization for Real-World Image Super-Resolution**](https://doi.org/10.1145/3767308.3835421) <br> | ACM MM | 2025-04 | - |
| [**EAM: Enhancing Anything with Diffusion Transformers for Blind Super-Resolution**](https://arxiv.org/abs/2505.05209) <br> | arXiv | 2025-05 | - |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) <br> | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) <br> | arXiv | 2025-05 | - |
| ![Star][s230] <br> [**OmniFuse: Composite Degradation-Robust Image Fusion with Language-Driven Semantics**](https://doi.org/10.1109/tpami.2025.3568433) <br> | TPAMI | 2025-05 | [Github](https://github.com/HaoZhang1018/OmniFuse) |
| [**TextSR: Diffusion Super-Resolution with Multilingual OCR Guidance**](https://arxiv.org/abs/2505.23119) <br> | arXiv | 2025-05 | - |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) <br> | NeurIPS | 2025-06 | - |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://doi.org/10.1145/3731715.3733439) <br> | ICMR | 2025-06 | - |
| ![Star][s182] <br> [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) <br> | ICLR | 2025-06 | [Github](https://github.com/cvlab-kaist/TAIR) |
| ![Star][s92] <br> [**Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html) <br> | NeurIPS | 2025-06 | [Github](https://github.com/mingcv/TADiSR) |
| [**Textual Semantic Guidance for Infrared and Visible Image Fusion**](https://www.ejournal.org.cn/en/article/doi/10.12263/DZXB.20250906/) <br> | Acta Electronica Sinica | 2025-06 | - |
| [**LLaVA-based semantic feature modulation diffusion model for underwater image enhancement**](https://doi.org/10.1016/j.inffus.2025.103566) <br> | Information Fusion | 2025-07 | - |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) <br> | arXiv | 2025-08 | - |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) <br> | arXiv | 2025-08 | - |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) <br> | CVPRW | 2025-09 | [Project](https://instructvton.github.io/instruct-vton.github.io/) |
| ![Star][s64] <br> [**LaTo: Landmark-Tokenized Diffusion Transformer for Fine-Grained Human Face Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/074b0ec9ba8709ce2d14cd46ea7294e9-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/alibaba/landmark-tokenized-dit) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) <br> | arXiv | 2025-09 | - |
| ![Star][s187] <br> [**RIS-FUSION: Rethinking Text-Driven Infrared and Visible Image Fusion from the Perspective of Referring Image Segmentation**](https://doi.org/10.1109/icassp55912.2026.11460485) <br> | ICASSP | 2025-09 | [Github](https://github.com/SijuMa2003/RIS-FUSION) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) <br> | Journal of Multimedia Information System | 2025-09 | - |
| ![Star](https://img.shields.io/github/stars/jmliu206/CoTAM.svg?style=social&label=Star) <br> [**When MLLMs Meet Compression Distortion: A Coding Paradigm Tailored to MLLMs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0cf3e7eefb9d643e93e16ff1d94090a7-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/jmliu206/CoTAM) |
| ![Star][s190] <br> [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://doi.org/10.1016/j.patcog.2026.115113) <br> | PR | 2025-10 | [Github](https://github.com/yiiizuo/Edit-Your-Interest) |
| [**GLYPH-SR: Can We Achieve Both High-Quality Image Super-Resolution and High-Fidelity Text Recovery via VLM-Guided Latent Diffusion Model?**](https://arxiv.org/abs/2510.26339) <br> | arXiv | 2025-10 | - |
| ![Star](https://img.shields.io/github/stars/thuyvuphuong/Region-in-Context.svg?style=social&label=Star) <br> [**Region in Context: Text-condition Image editing with Human-like semantic reasoning**](https://arxiv.org/abs/2510.16772) <br> | arXiv | 2025-10 | [Github](https://github.com/thuyvuphuong/Region-in-Context) |
| [**SRSR: Enhancing Semantic Accuracy in Real-World Image Super-Resolution with Spatially Re-Focused Text-Conditioning**](https://neurips.cc/virtual/2025/poster/115714) <br> | NeurIPS | 2025-10 | - |
| ![Star][s12] <br> [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Github](https://github.com/Roveer/Patch-Based-Adapter) |
| [**Measurement-Constrained Sampling for Text-Prompted Blind Face Restoration**](https://arxiv.org/abs/2511.14213) <br> | arXiv | 2025-11 | - |
| ![Star][s231] <br> [**PerTouch: VLM-Driven Agent for Personalized and Semantic Image Retouching**](https://doi.org/10.1609/aaai.v40i4.37264) <br> | AAAI | 2025-11 | [Github](https://github.com/Auroral703/PerTouch) |
| [**Prompt-Based Consistent Video Colorization**](https://doi.org/10.1007/978-3-032-10185-3_43) <br> | ICIAP | 2025-11 | - |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://doi.org/10.1609/aaai.v40i6.42464) <br> | AAAI | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) <br> | arXiv | 2025-11 | - |
| ![Star][s196] <br> [**EditMGT: Unleashing Potentials of Masked Generative Transformers in Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Chow_EditMGT_Unleashing_Potentials_of_Masked_Generative_Transformers_in_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2025-12 | [Github](https://github.com/weichow23/EditMGT) |
| ![Star][s131] <br> [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) <br> | ECCV | 2025-12 | [Github](https://github.com/JIA-Lab-research/RePlan) |
| ![Star][s199] <br> [**Towards Unified Semantic and Controllable Image Fusion: A Diffusion Transformer Approach**](https://doi.org/10.1109/tpami.2025.3642842) <br> | TPAMI | 2025-12 | [Github](https://github.com/Henry-Lee-real/DiTFuse) |
| ![Star][s200] <br> [**Unified Diffusion Transformer for High-fidelity Text-Aware Image Restoration**](https://arxiv.org/abs/2512.08922) <br> | arXiv | 2025-12 | [Github](https://github.com/cvlab-kaist/UniT) |
| [**TEXTS-Diff: Texts-Aware Diffusion Model for Real-World Text Image Super-Resolution**](https://doi.org/10.1109/icassp55912.2026.11460382) <br> | ICASSP | 2026-01 | - |
| ![Star][s133] <br> [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) <br> | ICML | 2026-02 | [Github](https://github.com/langmanbusi/CoCoEdit) |
| ![Star][s232] <br> [**Interaction-Consistent Object Removal via MLLM-Based Reasoning**](https://arxiv.org/abs/2602.01298) <br> | arXiv | 2026-02 | [Github](https://github.com/TainanKyle/REORM) |
| [**MCIE: Multimodal LLM-Driven Complex Instruction Image Editing with Spatial Guidance**](https://doi.org/10.1609/aaai.v40i4.37225) <br> | AAAI | 2026-02 | - |
| [**Tiled Prompts: Overcoming Prompt Misguidance in Image and Video Super-Resolution**](https://eccv.ecva.net/virtual/2026/poster/4355) <br> | ECCV | 2026-02 | [Project](https://bryanswkim.github.io/tiled-prompts/) |
| ![Star][s202] <br> [**Disentangled Textual Priors for Diffusion-based Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Disentangled_Textual_Priors_for_Diffusion-based_Image_Super-Resolution_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/JL6666JL/DTPSR) |
| [**Empowering Semantic-Sensitive Underwater Image Enhancement with VLM**](https://doi.org/10.1609/aaai.v40i5.37376) <br> | AAAI | 2026-03 | - |
| ![Star][s221] <br> [**OmniColor: A Unified Framework for Multi-modal Lineart Colorization**](https://eccv.ecva.net/virtual/2026/poster/4348) <br> | ECCV | 2026-03 | [Github](https://github.com/zhangxulu1996/OmniColor) |
| ![Star][s206] <br> [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) <br> | arXiv | 2026-04 | [Github](https://github.com/KlingAIResearch/ATR) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| [**Enhancing Single-Image Facial Demorphing using Multimodal Large Language Models**](https://arxiv.org/abs/2605.25442) <br> | arXiv | 2026-05 | [HuggingFace](https://huggingface.co/nitishshukla/demorphing_model_weights) |
| ![Star][s102] <br> [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) <br> | arXiv | 2026-05 | [Github](https://github.com/GeorgeMLP/sketch_edit) |
| ![Star][s72] <br> [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/NothingIknow/VLM-CC) |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://link.springer.com/article/10.1007/s10462-026-11602-w) <br> | AIR | 2026-06 | - |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) <br> | arXiv | 2026-06 | - |
| ![Star][s209] <br> [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://doi.org/10.5244/c.40.175) <br> | BMVC | 2026-06 | [Github](https://github.com/batuhanntosun/RG-FVR) |
| ![Star][s233] <br> [**ConFusion: Continuous Fusion Space Learning for Fine-Grained Controllable Infrared and Visible Image Fusion**](https://doi.org/10.1145/3767308.3836300) <br> | ACM MM | 2026-07 | [Github](https://github.com/HeyufeiAnto/Confusion) |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://openreview.net/forum?id=U8oZPCQSm3) <br> | ECCV WS (LoViF) | 2026-08 | - |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) <br> | arXiv | 2026-08 | - |
| ![Star][s212] <br> [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://doi.org/10.1007/978-3-032-37490-5_32) <br> | ECCV | 2026-09 | [Github](https://github.com/DragonisCV/EyeControl) |
| [**Paint Anything: Toward Any-Color Controllable Image Generation and Editing**](https://neurips.cc/virtual/2026/poster/149500) <br> | NeurIPS | 2026-09 | - |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://doi.org/10.1145/3767308.3835726) <br> | ACM MM | 2026-09 | - |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) <br> | arXiv | 2026-10 | - |
| ![Star][s80] <br> [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) <br> | arXiv | 2026-10 | [Github](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) <br> | arXiv | 2026-11 | - |
| [**FreeDeshadow: Shadow Removal for User-Specified Objects With Multimodal Prompts**](https://arxiv.org/abs/2611.14608) <br> | arXiv | 2026-11 | [Project](https://wzlwlm13.github.io/FreeDeshadow) |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) <br> | arXiv | 2026-11 | - |
| ![Star][s213] <br> [**Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning**](https://neurips.cc/virtual/2026/poster/150742) <br> | NeurIPS | 2026-11 | [Github](https://github.com/jasonleex1995/TAISR_needs_Reasoning) |
| [**Single Image Super-Resolution via Semantic Prompt and Cross-Modal Training on Content Area**](https://arxiv.org/abs/2611.12025) <br> | arXiv | 2026-11 | - |
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) <br> | arXiv | 2026-12 | - |
| [**EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement**](https://arxiv.org/abs/2612.16763) <br> | arXiv | 2026-12 | - |
| [**GoLoIR: A Global-to-Local Image Restoration Agent with Closed-Loop Mixture-of-Skills Evolution**](https://arxiv.org/abs/2612.16716) <br> | arXiv | 2026-12 | [Project](https://github.com/guanqiyuan/GoLoIR) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) <br> | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| [**R³: Region-Relation Reasoning for All-in-One Image Restoration**](https://arxiv.org/abs/2612.08933) <br> | arXiv | 2026-12 | - |

#### <a id="22-degradation-interpreter">2.2 Degradation Interpreter</a>

##### <a id="221-classification-and-embedding">2.2.1 Classification and embedding</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Exploring the Application of Large-Scale Pre-Trained Models on Adverse Weather Removal**](https://doi.org/10.1109/TIP.2024.3368961) <br> | TIP | 2023-06 | - |
| ![Star](https://img.shields.io/github/stars/noxsine/LDP.svg?style=social&label=Star) <br> [**LDP: Language-driven Dual-Pixel Image Defocus Deblurring Network**](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_LDP_Language-driven_Dual-Pixel_Image_Defocus_Deblurring_Network_CVPR_2024_paper.html) <br> | CVPR | 2023-07 | [Github](https://github.com/noxsine/LDP) |
| ![Star][s20] <br> [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) <br> | ECCV | 2023-10 | [Github](https://github.com/jiangyitong/AutoDIR) |
| ![Star][s21] <br> [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) <br> | ICLR | 2023-10 | [Github](https://github.com/Algolzw/daclip-uir) |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) <br> | arXiv | 2023-11 | - |
| ![Star][s84] <br> [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/hhb072/MPerceiver-Code) |
| ![Star][s161] <br> [**DaLPSR: Leverage Degradation-Aligned Language Prompt for Real-World Image Super-Resolution**](https://doi.org/10.1016/j.imavis.2026.105978) <br> | IVC | 2024-06 | [Github](https://github.com/puppy210/DaLPSR) |
| [**Universal Image Restoration with Text Prompt Diffusion**](https://mdpi-res.com/d_attachment/sensors/sensors-24-03917/article_deploy/sensors-24-03917.pdf) <br> | Sensors | 2024-06 | - |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3629686) <br> | TCSVT | 2024-07 | - |
| ![Star][s234] <br> [**OneRestore: A universal restoration framework for composite degradation**](https://doi.org/10.1007/978-3-031-72655-2_15) <br> | ECCV | 2024-07 | [Github](https://github.com/gy65896/OneRestore) |
| ![Star](https://img.shields.io/github/stars/sudraj2002/AWRaCLe.svg?style=social&label=Star) <br> [**AWRaCLe: All-Weather Image Restoration using Visual In-Context Learning**](https://doi.org/10.1609/aaai.v39i6.32716) <br> | AAAI | 2024-08 | [Github](https://github.com/sudraj2002/AWRaCLe) |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://doi.org/10.1109/trpms.2025.3628646) <br> | TRPMS | 2024-08 | - |
| ![Star](https://img.shields.io/github/stars/DavisWANG0/DAP-LED.svg?style=social&label=Star) <br> [**DAP-LED: Learning Degradation-Aware Priors with CLIP for Joint Low-light Enhancement and Deblurring**](https://doi.org/10.1109/icra55743.2025.11128232) <br> | ICRA | 2024-09 | [Github](https://github.com/DavisWANG0/DAP-LED) |
| [**UIR-LoRA: Achieving Universal Image Restoration through Multiple Low-Rank Adaptation**](https://arxiv.org/abs/2409.20197) <br> | arXiv | 2024-09 | [Project](https://github.com/Justones/UIR-LoRA) |
| ![Star][s6] <br> [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) <br> | arXiv | 2024-10 | [Github](https://github.com/shallowdream204/LoRA-IR) |
| [**All-in-One Transformer for Image Restoration Under Adverse Weather Degradations**](https://doi.org/10.1109/tpami.2026.3658598) <br> | TPAMI | 2024-11 | - |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://doi.org/10.1109/tmm.2025.3535316) <br> | TMM | 2024-11 | - |
| [**Leveraging vision-language prompts for real-world image restoration and enhancement**](https://doi.org/10.1016/j.cviu.2024.104222) <br> | CVIU | 2024-11 | - |
| [**Multi-modal degradation feature learning for unified image restoration based on contrastive learning**](https://doi.org/10.1016/j.neucom.2024.128955) <br> | Neurocomputing | 2024-11 | - |
| [**Adaptive Fuzzy Degradation Perception Based on CLIP Prior for All-in-One Image Restoration**](https://doi.org/10.1109/tfuzz.2024.3512864) <br> | TFS | 2024-12 | [Project](https://github.com/jackliu63656/ADPforAIR) |
| ![Star][s9] <br> [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) <br> | ICLR | 2024-12 | [Github](https://github.com/mrluin/UniRestorer) |
| [**RamIR: Reasoning and action prompting with Mamba for all-in-one image restoration**](https://doi.org/10.1007/s10489-024-06226-y) <br> | Applied Intelligence | 2025-01 | - |
| ![Star][s235] <br> [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/Linfeng-Tang/ControlFusion) |
| ![Star][s38] <br> [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/ZhehuiWu/MP-HSIR) |
| ![Star][s57] <br> [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/nonwhy/PURE) |
| ![Star][s114] <br> [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://doi.org/10.1109/tip.2025.3627860) <br> | TIP | 2025-03 | [Github](https://github.com/RongxinL/CyclicPrompt) |
| ![Star][s23] <br> [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/xianggkl/VLU-Net) |
| [**AgentPolyp: Accurate Polyp Segmentation via Image Enhancement Agent**](https://doi.org/10.1109/lsp.2025.3591721) <br> | SPL | 2025-04 | - |
| [**DA2Diff: Exploring Degradation-aware Adaptive Diffusion Priors for All-in-One Weather Restoration**](https://arxiv.org/abs/2504.05135) <br> | arXiv | 2025-04 | - |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://doi.org/10.1109/icme59968.2025.11209564) <br> | ICME | 2025-04 | - |
| [**CLIP-driven rain perception: Adaptive deraining with pattern-aware network routing and mask-guided cross-attention**](https://doi.org/10.1016/j.patcog.2025.112886) <br> | PR | 2025-06 | - |
| [**Degradation-Aware Image Enhancement via Vision-Language Classification**](https://doi.org/10.1109/mipr67560.2025.00050) <br> | MIPR | 2025-06 | - |
| ![Star][s215] <br> [**M2Restore: Mixture-of-Experts-based Mamba-CNN Fusion Framework for All-in-One Image Restoration**](https://doi.org/10.1109/tip.2025.3638662) <br> | TIP | 2025-06 | [Github](https://github.com/yz-wang/M2Restore) |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://doi.org/10.1007/s10278-025-01617-0) <br> | J. Imaging Inform. Med. | 2025-07 | - |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://doi.org/10.1007/s44267-025-00083-0) <br> | VisIntell | 2025-07 | [Project](https://github.com/wangzrk/DehazeMamba) |
| ![Star][s216] <br> [**HVI-CIDNet+: Beyond Extreme Darkness for Low-Light Image Enhancement**](https://doi.org/10.1109/tcsvt.2026.3710237) <br> | TCSVT | 2025-07 | [Github](https://github.com/Fediory/HVI-CIDNet) |
| ![Star][s40] <br> [**When Schrödinger Bridge Meets Real-World Image Dehazing with Unpaired Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Lan_When_Schrodinger_Bridge_Meets_Real-World_Image_Dehazing_with_Unpaired_Training_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/ywxjm/DehazeSB) |
| [**Enhancing Image Deraining Through VLM-Based Data Refinement and Classification**](https://doi.org/10.1109/icip55913.2025.11084283) <br> | ICIP | 2025-08 | - |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) <br> | Scientific Reports | 2025-08 | - |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://doi.org/10.1109/jstsp.2025.3627128) <br> | JSTSP | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| ![Star][s219] <br> [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://doi.org/10.1609/aaai.v40i8.37548) <br> | AAAI | 2025-11 | [Github](https://github.com/doudou845133/MdaIF) |
| [**Mixture of Ranks with Degradation-Aware Routing for One-Step Real-World Image Super-Resolution**](https://doi.org/10.1609/aaai.v40i6.42469) <br> | AAAI | 2025-11 | - |
| ![Star][s25] <br> [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) <br> | Scientific Reports | 2025-11 | [Github](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| ![Star](https://img.shields.io/github/stars/ChunmingHe/NUN.svg?style=social&label=Star) <br> [**Nested Unfolding Network for Real-World Concealed Object Segmentation**](https://doi.org/10.1007/978-3-032-37372-4_12) <br> | ECCV | 2025-11 | [Github](https://github.com/ChunmingHe/NUN) |
| [**Learning Ordinal Degradation Representations with Textual Priors for Diffusion-Based Blind Image Super-Resolution**](https://arxiv.org/abs/2512.10340) <br> | arXiv | 2025-12 | [Project](https://shyandram.dev/projects/diffusion-sr.html) |
| [**Vision-Language Model Guided Image Restoration**](https://doi.org/10.1016/j.imavis.2026.106091) <br> | IVC | 2025-12 | - |
| ![Star][s220] <br> [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://doi.org/10.1609/aaai.v40i15.38284) <br> | AAAI | 2026-01 | [Github](https://github.com/House-yuyu/ClearAIR) |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://doi.org/10.1109/ICASSP55912.2026.11462118) <br> | ICASSP | 2026-01 | - |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) <br> | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| [**CDSM-Net: Mixed Degradation-Aware Image Restoration via Vision–Language Guidance and Multi-Label Semantic Modulation**](https://doi.org/10.1109/access.2026.3677023) <br> | IEEE Access | 2026-03 | - |
| [**All-in-one Adverse Weather Removal via Prior-modulated and Velocity-constrained Rectified Flow**](https://neurips.cc/virtual/2026/poster/149069) <br> | NeurIPS | 2026-05 | [Project](https://github.com/dongw22/PVRF) |
| ![Star][s72] <br> [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/NothingIknow/VLM-CC) |
| ![Star][s17] <br> [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://doi.org/10.1016/j.isprsjprs.2026.07.028) <br> | ISPRS JPRS | 2026-07 | [Github](https://github.com/zzaiyan/CoRE-UIR) |
| ![Star][s122] <br> [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://doi.org/10.1109/tip.2026.3715751) <br> | TIP | 2026-07 | [Github](https://github.com/fanamber831/DCMPC-Net) |
| [**Beyond Uniform Restoration: Empowering All-in-One Restoration with Pixel-Level Multimodal Guidance**](https://doi.org/10.1145/3767308.3835303) <br> | ACM MM | 2026-08 | - |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) <br> | arXiv | 2026-08 | - |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) <br> | arXiv | 2026-08 | - |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) <br> | arXiv | 2026-11 | - |
| [**Beyond Additive Composition: Interventional Modeling of State-Dependent Cross-Degradation Responses for Composite Image Restoration**](https://arxiv.org/abs/2611.23889) <br> | arXiv | 2026-11 | - |
| ![Star](https://img.shields.io/github/stars/moriyaya/DeLang-SR.svg?style=social&label=Star) <br> [**Decoupling Direction and Magnitude: Language-Steered Flow Matching for Super-Resolution in the Dark**](https://neurips.cc/virtual/2026/poster/149168) <br> | NeurIPS | 2026-11 | [Github](https://github.com/moriyaya/DeLang-SR) |
| ![Star][s223] <br> [**Omni-H3-Image: Constrained Foundation Priors Usher in a New Era of All-in-One Blind Image Restoration**](https://arxiv.org/abs/2611.28836) <br> | arXiv | 2026-11 | [Github](https://github.com/RedRoman/Omni-H3) |
| [**TDD: Target-Discrepancy Distillation for Underwater Image Enhancement**](https://arxiv.org/abs/2611.32467) <br> | arXiv | 2026-11 | - |

##### <a id="222-generated-descriptions-and-scores">2.2.2 Generated descriptions and scores</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Image Super-Resolution with Text Prompt Diffusion**](https://arxiv.org/abs/2311.14282) <br> | arXiv | 2023-11 | [Project](https://github.com/zhengchen1999/PromptSR) |
| ![Star](https://img.shields.io/github/stars/noxsine/LDR.svg?style=social&label=Star) <br> [**Language-driven All-in-one Adverse Weather Removal**](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_Language-driven_All-in-one_Adverse_Weather_Removal_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/noxsine/LDR) |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) <br> | arXiv | 2024-01 | - |
| ![Star][s156] <br> [**XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1755_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/quyp2000/XPSR) |
| ![Star][s160] <br> [**PromptFix: You Prompt and We Fix the Photo**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/468c9ec4215e05b6488ac307d377662e-Abstract-Conference.html) <br> | NeurIPS | 2024-05 | [Github](https://github.com/yeates/PromptFix) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) <br> | NeurIPS | 2024-07 | - |
| [**Training-Free Large Model Priors for Multiple-in-One Image Restoration**](https://arxiv.org/abs/2407.13181) <br> | arXiv | 2024-07 | - |
| ![Star][s53] <br> [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) <br> | ECCV | 2024-07 | [Github](https://github.com/IntMeGroup/UniProcessor) |
| ![Star][s86] <br> [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Github](https://github.com/Kaiwen-Zhu/AgenticIR) |
| ![Star][s236] <br> [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://doi.org/10.1145/3696409.3700178) <br> | MMAsia | 2024-10 | [Github](https://github.com/wangzrk/LMHaze) |
| ![Star][s8] <br> [**Low-Light Image Enhancement via Generative Perceptual Priors**](https://doi.org/10.1609/aaai.v39i10.33168) <br> | AAAI | 2024-12 | [Github](https://github.com/LowLevelAI/GPP-LLIE) |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-03 | - |
| [**Multi-Agent Image Restoration**](https://doi.org/10.1007/s11263-026-02792-5) <br> | IJCV | 2025-03 | - |
| ![Star][s57] <br> [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/nonwhy/PURE) |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://doi.org/10.1109/tcsvt.2025.3545795) <br> | TCSVT | 2025-03 | - |
| ![Star][s58] <br> [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/LYL1015/JarvisIR) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) <br> | arXiv | 2025-04 | - |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| ![Star][s237] <br> [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) <br> | NeurIPS | 2025-07 | [Github](https://github.com/taco-group/4KAgent) |
| ![Star][s183] <br> [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://openaccess.thecvf.com/content/CVPR2026F/html/Sun_Adapting_Large_VLMs_with_Iterative_and_Manual_Instructions_for_Generative_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-07 | [Github](https://github.com/sunxiaoran01/VLM-IMI) |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://doi.org/10.1007/s44267-025-00083-0) <br> | VisIntell | 2025-07 | [Project](https://github.com/wangzrk/DehazeMamba) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) <br> | WACV | 2025-07 | - |
| [**SurgVisAgent: Multimodal Agentic Model for Versatile Surgical Visual Enhancement**](https://arxiv.org/abs/2507.02252) <br> | arXiv | 2025-07 | - |
| ![Star][s186] <br> [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://doi.org/10.1109/tip.2026.3690324) <br> | TIP | 2025-08 | [Github](https://github.com/Feecuin/AWM-Fuse) |
| [**VLM-Augmented Degradation Modeling for Image Restoration Under Adverse Weather Conditions**](https://doi.org/10.1109/icac65379.2025.11196306) <br> | ICAC | 2025-08 | - |
| ![Star][s118] <br> [**FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_FAPE-IR_Frequency-Aware_Planning_and_Execution_Framework_for_All-in-One_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/Programmergg/FAPE-IR) |
| [**Zero-Reference Joint Low-Light Enhancement and Deblurring via Visual Autoregressive Modeling with VLM-Derived Modulation**](https://doi.org/10.1609/aaai.v40i5.37363) <br> | AAAI | 2025-11 | [Project](https://github.com/LowLevelAI/VAR-LIDE) |
| [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-12 | [Project](https://github.com/lwq20020127/UARE) |
| ![Star][s220] <br> [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://doi.org/10.1609/aaai.v40i15.38284) <br> | AAAI | 2026-01 | [Github](https://github.com/House-yuyu/ClearAIR) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) <br> | arXiv | 2026-02 | - |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | - |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) <br> | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| ![Star][s203] <br> [**QUSR: Quality-Aware and Uncertainty-Guided Image Super-Resolution Diffusion Model**](https://doi.org/10.1109/icassp55912.2026.11463743) <br> | ICASSP | 2026-03 | [Github](https://github.com/oTvTog/QUSR) |
| ![Star][s100] <br> [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/saic-fi/RAR) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) <br> | AAAI | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**RIRF: Reasoning Image Restoration Framework**](https://arxiv.org/abs/2604.09511) <br> | arXiv | 2026-04 | - |
| ![Star][s238] <br> [**Degradation-Resistant Infrared-Visible Image Fusion With Auto-Generated Textual Objectives and Embedded Contrastive Learning**](https://doi.org/10.1109/tits.2026.3691773) <br> | T-ITS | 2026-05 | [Github](https://github.com/wyhlaowang/AutoFuse) |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) <br> | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| [**EvoIR-Agent: Self-Evolving Image Restoration Agentic System via Experience-Driven Learning**](https://arxiv.org/abs/2605.22208) <br> | arXiv | 2026-05 | [Project](https://github.com/rightleft-123/EvoIRAgent) |
| ![Star][s208] <br> [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) <br> | arXiv | 2026-05 | [Github](https://github.com/PolyU-VCLab/GGT-100K) |
| [**Leveraging Multimodal Large Language Models for All-in-One Image Restoration via a Mixture of Frequency Experts**](https://arxiv.org/abs/2605.11444) <br> | arXiv | 2026-05 | - |
| ![Star][s134] <br> [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) <br> | NeurIPS | 2026-05 | [Github](https://github.com/xsyshuishui/Opera) |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) <br> | ECCV | 2026-06 | - |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) <br> | arXiv | 2026-07 | - |
| ![Star][s122] <br> [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://doi.org/10.1109/tip.2026.3715751) <br> | TIP | 2026-07 | [Github](https://github.com/fanamber831/DCMPC-Net) |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) <br> | arXiv | 2026-08 | - |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) <br> | arXiv | 2026-08 | - |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) <br> | arXiv | 2026-09 | - |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | - |
| ![Star][s78] <br> [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) <br> | arXiv | 2026-10 | [Github](https://github.com/heli-qi/EORestore-Agent) |
| ![Star][s239] <br> [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) <br> | arXiv | 2026-10 | [Github](https://github.com/PolyU-VCLab/HarnessIR) |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) <br> | arXiv | 2026-11 | - |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) <br> | arXiv | 2026-11 | - |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) <br> | arXiv | 2026-11 | - |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) <br> | arXiv | 2026-11 | - |
| ![Star][s240] <br> [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) <br> | NeurIPS | 2026-11 | [Github](https://github.com/ChenDoubleJ/V2VFusion) |
| [**GoLoIR: A Global-to-Local Image Restoration Agent with Closed-Loop Mixture-of-Skills Evolution**](https://arxiv.org/abs/2612.16716) <br> | arXiv | 2026-12 | [Project](https://github.com/guanqiyuan/GoLoIR) |
| [**R³: Region-Relation Reasoning for All-in-One Image Restoration**](https://arxiv.org/abs/2612.08933) <br> | arXiv | 2026-12 | - |

##### <a id="223-task-and-degradation-prompts">2.2.3 Task and degradation prompts</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Image Super-Resolution with Text Prompt Diffusion**](https://arxiv.org/abs/2311.14282) <br> | arXiv | 2023-11 | [Project](https://github.com/zhengchen1999/PromptSR) |
| [**SPIRE: Semantic Prompt-Driven Image Restoration**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5700_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Project](https://chenyangqiqi.github.io/tip) |
| ![Star](https://img.shields.io/github/stars/MoTong-AI-studio/TextPromptIR.svg?style=social&label=Star) <br> [**Textual Prompt Guided Image Restoration**](https://doi.org/10.1016/j.engappai.2025.110981) <br> | EAAI | 2023-12 | [Github](https://github.com/MoTong-AI-studio/TextPromptIR) |
| ![Star][s109] <br> [**InstructIR: High-Quality Image Restoration Following Human Instructions**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5238_ECCV_2024_paper.php) <br> | ECCV | 2024-01 | [Github](https://github.com/mv-lab/InstructIR) |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) <br> | arXiv | 2024-01 | - |
| ![Star][s241] <br> [**Text-IF: Leveraging Semantic Text Guidance for Degradation-Aware and Interactive Image Fusion**](https://openaccess.thecvf.com/content/CVPR2024/html/Yi_Text-IF_Leveraging_Semantic_Text_Guidance_for_Degradation-Aware_and_Interactive_Image_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/XunpengYi/Text-IF) |
| [**Referring flexible image restoration**](https://doi.org/10.1016/j.eswa.2025.126857) <br> | ESWA | 2024-04 | [Project](https://github.com/GuanRunwei/FIR-CP) |
| ![Star][s234] <br> [**OneRestore: A universal restoration framework for composite degradation**](https://doi.org/10.1007/978-3-031-72655-2_15) <br> | ECCV | 2024-07 | [Github](https://github.com/gy65896/OneRestore) |
| ![Star](https://img.shields.io/github/stars/buuzhangsen/AM-PromptIR.svg?style=social&label=Star) <br> [**Adaptive multi-modal prompting for universal image restoration amidst diverse degradations**](https://doi.org/10.1007/s00371-025-04023-3) <br> | TVC | 2024-11 | [Github](https://github.com/buuzhangsen/AM-PromptIR) |
| ![Star][s87] <br> [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://doi.org/10.1109/tgrs.2026.3660506) <br> | TGRS | 2024-11 | [Github](https://github.com/chingheng0808/PromptHSI) |
| ![Star][s88] <br> [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://doi.org/10.1007/s00371-026-04362-9) <br> | TVC | 2024-12 | [Github](https://github.com/QianfengY/TVI-Derain) |
| [**TSCnet: A Text-driven Semantic-level Controllable Framework for Customized Low-Light Image Enhancement**](https://doi.org/10.1016/j.neucom.2025.129509) <br> | Neurocomputing | 2025-01 | [Project](https://miaorain.github.io/lowlight09.github.io/) |
| ![Star][s235] <br> [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/Linfeng-Tang/ControlFusion) |
| ![Star][s229] <br> [**InstructRestore: Region-Customized Image Restoration with Human Instructions**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3fb97beb678a1c46bf25f40b3a8c6f98-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/shuaizhengliu/InstructRestore) |
| [**MMAIF: Multi-task and Multi-degradation All-in-One for Image Fusion with Language Guidance**](https://openaccess.thecvf.com/content/ICCV2025/html/Cao_MMAIF_Multi-task_and_Multi-degradation_All-in-One_for_Image_Fusion_with_Language_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Project](https://github.com/294coder/MMAIF) |
| [**Prompt-Guided Region-Adaptive Enhancement for Aesthetic Low-Light Imaging**](https://doi.org/10.1007/978-981-95-5702-8_37) <br> | PRCV | 2025-03 | - |
| [**UniCoRN: Latent Diffusion-based Unified Controllable Image Restoration Network across Multiple Degradations**](https://openaccess.thecvf.com/content/WACV2026/html/Mandal_UniCoRN_Latent_Diffusion-based_Unified_Controllable_Image_Restoration_Network_across_Multiple_WACV_2026_paper.html) <br> | WACV | 2025-03 | [Project](https://github.com/unc-vcail/unicorn) |
| ![Star][s181] <br> [**Lumina-OmniLV: A Unified Multimodal Framework for General Low-Level Vision**](https://doi.org/10.1007/978-3-032-37041-9_22) <br> | ECCV | 2025-04 | [Github](https://github.com/Andrew0613/Lumina-Omnilv) |
| ![Star][s242] <br> [**Robust Fusion Controller: Degradation-Aware Image Fusion with Fine-Grained Language Instructions**](https://doi.org/10.1609/aaai.v40i15.38240) <br> | AAAI | 2025-04 | [Github](https://github.com/HaoZhang1018/RFC) |
| [**A Preliminary Study on GPT-Image Generation Model for Image Restoration**](https://doi.org/10.1109/ICME66108.2026.11791466) <br> | ICME | 2025-05 | [Project](https://github.com/noxsine/GPT_Restoration) |
| ![Star](https://img.shields.io/github/stars/TxpHome/DFPIR.svg?style=social&label=Star) <br> [**Degradation-Aware Feature Perturbation for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Degradation-Aware_Feature_Perturbation_for_All-in-One_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-05 | [Github](https://github.com/TxpHome/DFPIR) |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) <br> | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**CT-MIE: Computed Tomography Multi-Task Image Enhancement via Vision-Language Model**](https://doi.org/10.1109/icme59968.2025.11209378) <br> | ICME | 2025-06 | [Project](https://github.com/zyc-123/CT-MIE) |
| ![Star][s183] <br> [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://openaccess.thecvf.com/content/CVPR2026F/html/Sun_Adapting_Large_VLMs_with_Iterative_and_Manual_Instructions_for_Generative_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-07 | [Github](https://github.com/sunxiaoran01/VLM-IMI) |
| [**UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html) <br> | CVPR | 2025-07 | - |
| [**Dual-Domain Perspective on Degradation-Aware Fusion: A VLM-Guided Robust Infrared and Visible Image Fusion Framework**](https://doi.org/10.1016/j.infrared.2026.106561) <br> | Infrared Physics & Technology | 2025-09 | - |
| ![Star](https://img.shields.io/github/stars/AdvancedPhotonSource/aether.svg?style=social&label=Star) <br> [**Fidelity-Preserving Enhancement of Ptychography with Foundational Text-to-Image Models**](https://doi.org/10.1364/optica.579456) <br> | Optica | 2025-09 | [Github](https://github.com/AdvancedPhotonSource/aether) |
| ![Star][s243] <br> [**A VLM guided network coupling degradation modeling for degradation aware infrared and visible image fusion**](https://www.nature.com/articles/s41598-026-38181-8) <br> | Scientific Reports | 2025-10 | [Github](https://github.com/Lmmh058/VGDCFusion) |
| [**PixTalk: Controlling Photorealistic Image Processing and Editing with Language**](https://openaccess.thecvf.com/content/ICCV2025/html/Conde_PixTalk_Controlling_Photorealistic_Image_Processing_and_Editing_with_Language_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Project](https://github.com/mv-lab/pixtalk) |
| ![Star][s66] <br> [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) <br> | arXiv | 2025-11 | [Github](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs) |
| ![Star](https://img.shields.io/github/stars/Evergreen0929/UniSER-Datasets.svg?style=social&label=Star) <br> [**UniSER: A Foundation Model for Unified Soft Effects Removal**](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_UniSER_A_Foundation_Model_for_Unified_Soft_Effects_Removal_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/Evergreen0929/UniSER-Datasets) |
| ![Star][s244] <br> [**Zero-Shot Video Deraining with Video Diffusion Models**](https://openaccess.thecvf.com/content/WACV2026/html/Varanka_Zero-Shot_Video_Deraining_with_Video_Diffusion_Models_WACV_2026_paper.html) <br> | WACV | 2025-11 | [Github](https://github.com/tvaranka/ZSVD) |
| ![Star][s97] <br> [**Edit2Restore: Few-Shot Image Restoration via Parameter-Efficient Adaptation of Pre-trained Editing Models**](https://arxiv.org/abs/2601.03391) <br> | ECCV WS (LoViF) | 2026-01 | [Github](https://github.com/makinyilmaz/Edit2Restore) |
| [**Text Controllable PET Image Denoising**](https://doi.org/10.1117/12.3085804) <br> | SPIE | 2026-01 | - |
| [**CDSM-Net: Mixed Degradation-Aware Image Restoration via Vision–Language Guidance and Multi-Label Semantic Modulation**](https://doi.org/10.1109/access.2026.3677023) <br> | IEEE Access | 2026-03 | - |
| ![Star][s99] <br> [**Real-world unified denoising for multi-organ fast MRI: a large-scale prospective validation**](https://www.nature.com/articles/s41746-026-02548-y) <br> | npj Digital Medicine | 2026-03 | [Github](https://github.com/cgqzsyc/Real-world_MRI_Denoising) |
| ![Star][s204] <br> [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) <br> | arXiv | 2026-04 | [Github](https://github.com/yc-cui/LLaRS) |
| ![Star][s245] <br> [**All-In-One medical image restoration via Text-Guided prompting and Dual-Domain modeling**](https://doi.org/10.1016/j.inffus.2026.104558) <br> | Information Fusion | 2026-06 | [Github](https://github.com/gluucose/UniMedIR) |
| ![Star][s246] <br> [**InstantRetouch: Efficient and High-Fidelity Instruction-Guided Image Retouching with Bilateral Space**](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_InstantRetouch_Efficient_and_High-Fidelity_Instruction-Guided_Image_Retouching_with_Bilateral_Space_CVPR_2026_paper.html) <br> | CVPR | 2026-06 | [Github](https://github.com/OpenImagingLab/InstantRetouch) |
| ![Star][s247] <br> [**DiffCVE: Diffusion-based Compressed Video Enhancement**](https://arxiv.org/abs/2607.07195) <br> | arXiv | 2026-07 | [Github](https://github.com/wqmaker/DiffCVE) |
| ![Star](https://img.shields.io/github/stars/vincentweikey/RTE-FM-Dehazer.svg?style=social&label=Star) <br> [**RTE-FM-Dehazer: Radiative Transfer Equation Inspired Flow Matching for Real-World Image Dehazing**](https://eccv.ecva.net/virtual/2026/poster/4242) <br> | ECCV | 2026-07 | [Github](https://github.com/vincentweikey/RTE-FM-Dehazer) |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) <br> | arXiv | 2026-08 | - |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://doi.org/10.55092/aias20260008) <br> | AIAS | 2026-09 | - |
| [**TAIR: Text-Guided Adaptive Prompt Refinement for Coarse-to-Fine all-in-One Medical Image Restoration**](https://doi.org/10.1007/978-3-032-38179-8_52) <br> | MICCAI | 2026-09 | - |
| [**Rethinking Underwater Image Enhancement: Learning through Text-Guided Degradation Curriculum**](https://arxiv.org/abs/2610.29569) <br> | arXiv | 2026-10 | [Project](https://github.com/ANTIT-Pixel/Rethinking-Underwater-Image-Enhancement) |
| [**Blind One-to-Any Image Restoration via a Degradation-Aligned Feature Frame**](https://arxiv.org/abs/2612.17964) <br> | arXiv | 2026-12 | - |
| [**FourRestore: Exploring Lightweight Architectures for Composite Image Restoration**](https://arxiv.org/abs/2612.13873) <br> | WACV WS (WVAQ) | 2026-12 | - |
| ![Star][s248] <br> [**SHARP: A Self-Improving Hyperspectral Agent for Restoration and Planning**](https://arxiv.org/abs/2612.07138) <br> | arXiv | 2026-12 | [Github](https://github.com/ZhehuiWu/SHARP) |

#### <a id="23-quality-evaluator">2.3 Quality Evaluator</a>

##### <a id="231-assessment-models">2.3.1 Assessment models</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Making a “Completely Blind” Image Quality Analyzer**](https://doi.org/10.1109/LSP.2012.2227726) <br> | SPL | 2012-11 | [Project](https://live.ece.utexas.edu/research/quality/niqe_release.zip) |
| ![Star][s83] <br> [**MUSIQ: Multi-Scale Image Quality Transformer**](https://openaccess.thecvf.com/content/ICCV2021/html/Ke_MUSIQ_Multi-Scale_Image_Quality_Transformer_ICCV_2021_paper.html) <br> | ICCV | 2021-08 | [Github](https://github.com/google-research/google-research/tree/master/musiq) |
| ![Star][s1] <br> [**Exploring CLIP for Assessing the Look and Feel of Images**](https://doi.org/10.1609/aaai.v37i2.25353) <br> | AAAI | 2022-07 | [Github](https://github.com/IceClear/CLIP-IQA) |
| ![Star][s2] <br> [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/zwx8981/LIQE) |
| ![Star][s83] <br> [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/google-research/google-research/tree/master/vila) |
| ![Star][s249] <br> [**Q-Bench: A Benchmark for General-Purpose Foundation Models on Low-level Vision**](https://iclr.cc/virtual/2024/poster/19616) <br> | ICLR | 2023-09 | [Github](https://github.com/Q-Future/Q-Bench) |
| ![Star][s50] <br> [**Q-Instruct: Improving Low-Level Visual Abilities for Multi-Modality Foundation Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Q-Instruct_Improving_Low-level_Visual_Abilities_for_Multi-modality_Foundation_Models_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/Q-Future/Q-Instruct) |
| ![Star][s5] <br> [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s51] <br> [**Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels**](https://proceedings.mlr.press/v235/wu24ah.html) <br> | ICML | 2023-12 | [Github](https://github.com/Q-Future/Q-Align) |
| ![Star][s249] <br> [**Q-Bench+: A Benchmark for Multi-Modal Foundation Models on Low-Level Vision From Single Images to Pairs**](https://doi.org/10.1109/tpami.2024.3445770) <br> | TPAMI | 2024-02 | [Github](https://github.com/Q-Future/Q-Bench) |
| ![Star][s4] <br> [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) <br> | arXiv | 2024-03 | [Github](https://github.com/miccunifi/QualiCLIP) |
| ![Star][s5] <br> [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://doi.org/10.1109/tip.2025.3639998) <br> | TIP | 2024-05 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s85] <br> [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) <br> | arXiv | 2024-06 | [Github](https://github.com/zht8506/UniQA) |
| ![Star][s32] <br> [**CLIP-AGIQA: Boosting the Performance of AI-Generated Image Quality Assessment with CLIP**](https://doi.org/10.1007/978-3-031-78125-4_4) <br> | ICPR | 2024-08 | [Github](https://github.com/wzczc/CLIP-AGIQA) |
| [**Dog-IQA: Standard-guided Zero-shot MLLM for Mix-grained Image Quality Assessment**](https://arxiv.org/abs/2410.02505) <br> | arXiv | 2024-10 | [Project](https://github.com/Kai-Liu001/Dog-IQA) |
| ![Star][s56] <br> [**Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution**](https://openaccess.thecvf.com/content/CVPR2025/html/You_Teaching_Large_Language_Models_to_Regress_Accurate_Image_Quality_Scores_CVPR_2025_paper.html) <br> | CVPR | 2025-01 | [Github](https://github.com/zhiyuanyou/DeQA-Score) |
| ![Star][s10] <br> [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://doi.org/10.1109/ISCAS56072.2025.11043366) <br> | ISCAS | 2025-02 | [Github](https://github.com/JunFu1995/CLIP-DQA) |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://doi.org/10.1109/tcsvt.2026.3657415) <br> | TCSVT | 2025-04 | - |
| ![Star][s59] <br> [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) <br> | arXiv | 2025-04 | [Github](https://github.com/yeppp27/Q-Adapt) |
| ![Star][s115] <br> [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) <br> | NeurIPS | 2025-05 | [Github](https://github.com/PKU-YuanGroup/ImgEdit) |
| ![Star][s61] <br> [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-05 | [Github](https://github.com/aimagelab/DICE) |
| [**BPCLIP: A Bottom-up Image Quality Assessment from Distortion to Semantics Based on CLIP**](https://doi.org/10.1109/icme59968.2025.11209992) <br> | ICME | 2025-06 | - |
| [**Q-Ponder: A Unified Training Pipeline for Reasoning-based Visual Quality Assessment**](https://arxiv.org/abs/2506.05384) <br> | arXiv | 2025-06 | [Project](https://github.com/vivoCameraResearch/Q-Ponder) |
| ![Star][s127] <br> [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://doi.org/10.1609/aaai.v40i15.38285) <br> | AAAI | 2025-06 | [Github](https://github.com/xuanyuzhang21/VQ-Insight) |
| [**Hallucination Score: Towards Mitigating Hallucinations in Generative Image Super-Resolution**](https://arxiv.org/abs/2507.14367) <br> | arXiv | 2025-07 | - |
| ![Star][s24] <br> [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://doi.org/10.1609/aaai.v40i11.37846) <br> | AAAI | 2025-08 | [Github](https://github.com/sxfly99/FGResQ) |
| ![Star][s41] <br> [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) <br> | ICML | 2025-08 | [Github](https://github.com/xiao-mi-d/Q-CLIP) |
| ![Star][s128] <br> [**Refine-IQA: Multi-Stage Reinforcement Finetuning for Perceptual Image Quality Assessment**](https://doi.org/10.1609/aaai.v40i27.39387) <br> | AAAI | 2025-08 | [Github](https://github.com/jzhws/VisualQualityAssessment-RL-Trainer) |
| [**Segmenting and Understanding: Region-aware Semantic Attention for Fine-grained Image Quality Assessment with Large Language Models**](https://arxiv.org/abs/2508.07818) <br> | arXiv | 2025-08 | - |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) <br> | arXiv | 2025-09 | - |
| [**CLIP-DQA V2: Exploring CLIP for Dehazed Image Quality Assessment From a Fragment-Level Perspective**](https://doi.org/10.1109/lsp.2025.3615082) <br> | IEEE SPL | 2025-09 | - |
| ![Star][s250] <br> [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TIGER-AI-Lab/EditReward) |
| ![Star][s11] <br> [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TianyuCodings/EdiVal) |
| ![Star][s42] <br> [**Parameter-Efficient Adaptation of mPLUG-Owl2 via Pixel-Level Visual Prompts for NR-IQA**](https://arxiv.org/abs/2509.03494) <br> | arXiv | 2025-09 | [Github](https://github.com/yahya-ben/mplug2-vp-for-nriqa) |
| ![Star][s93] <br> [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) <br> | WACV | 2025-09 | [Github](https://github.com/drkkgy/NR_IQA_AGM) |
| ![Star][s129] <br> [**Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/bytedance/EvoQuality) |
| ![Star][s119] <br> [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) <br> | arXiv | 2025-11 | [Github](https://github.com/itu-biai/medsiglip-ldct-iqa) |
| ![Star][s96] <br> [**Revisiting MLLM Based Image Quality Assessment: Errors and Remedy**](https://doi.org/10.1609/aaai.v40i11.37908) <br> | AAAI | 2025-11 | [Github](https://github.com/2kxx/Q-Scorer) |
| ![Star](https://img.shields.io/github/stars/ZedFu/IQARAG.svg?style=social&label=Star) <br> [**Enhancing Image Quality Assessment Ability of LMMs via Retrieval-Augmented Generation**](https://doi.org/10.1109/ICME66108.2026.11790775) <br> | ICME | 2026-01 | [Github](https://github.com/ZedFu/IQARAG) |
| ![Star][s132] <br> [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) <br> | arXiv | 2026-01 | [Github](https://github.com/aba122/Q-Hawkeye) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) <br> | NeurIPS | 2026-01 | - |
| [**QualiRAG: Retrieval-Augmented Generation for Visual Quality Understanding**](https://arxiv.org/abs/2601.18195) <br> | arXiv | 2026-01 | [Project](https://github.com/clh124/QualiRAG) |
| ![Star][s13] <br> [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://doi.org/10.1007/978-3-032-37026-6_34) <br> | ECCV | 2026-01 | [Github](https://github.com/EthanLiang99/Zoom-IQA) |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://doi.org/10.1109/tcsvt.2026.3734768) <br> | TCSVT | 2026-02 | - |
| ![Star][s44] <br> [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) <br> | CVPR | 2026-02 | [Github](https://github.com/FluoCLIP/FluoCLIP) |
| ![Star][s251] <br> [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) <br> | arXiv | 2026-02 | [Github](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge) |
| ![Star][s252] <br> [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/ChonghuinanWang/CREval) |
| ![Star][s98] <br> [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) <br> | ECCV | 2026-03 | [Github](https://github.com/IntMeGroup/EditHF) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://doi.org/10.1016/j.displa.2026.103494) <br> | Displays | 2026-03 | - |
| [**ME-IQA: Memory-Enhanced Image Quality Assessment via Re-Ranking**](https://eccv.ecva.net/virtual/2026/poster/4785) <br> | ECCV | 2026-03 | - |
| ![Star][s68] <br> [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) <br> | arXiv | 2026-03 | [Github](https://github.com/YuxuanJJ/Q-Tacit) |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Project](https://github.com/lizhuangzi/R4-CGQA) |
| ![Star][s101] <br> [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/shreshthsaini/Beyond8Bits) |
| [**EvaNet: Toward More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://doi.org/10.1109/tpami.2026.3681958) <br> | TPAMI | 2026-04 | [Project](https://github.com/AWCXV/EvaNet) |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) <br> | arXiv | 2026-04 | - |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) <br> | AAAI | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Zhang_Redefining_Quality_Criteria_and_Distance-Aware_Score_Modeling_for_Image_Editing_CVPRW_2026_paper.html) <br> | CVPRW | 2026-04 | - |
| ![Star][s69] <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) <br> | arXiv | 2026-05 | - |
| ![Star][s120] <br> [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) <br> | CVPRW | 2026-05 | [Github](https://github.com/yousranb/CT-DEGRADBENCH) |
| ![Star][s253] <br> [**Employing Vision-Language Models for Face Image Quality Assessment**](https://doi.org/10.1109/fg67764.2026.11557013) <br> | FG | 2026-05 | [Github](https://github.com/ThEnded32/VLM4FIQA) |
| ![Star][s103] <br> [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://doi.org/10.1109/qomex69967.2026.11618383) <br> | QoMEX | 2026-06 | [Github](https://github.com/swarna96/DAL-PCQA) |
| ![Star][s14] <br> [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://doi.org/10.1109/ICME66108.2026.11790760) <br> | ICME | 2026-06 | [Github](https://github.com/YMlinfeng/MST-CLIPIQA) |
| ![Star][s15] <br> [**Learning Where to Look and How to Judge: Resolution-agnostic Image Quality Assessment with Quality-aware Saliency**](https://openaccess.thecvf.com/content/CVPR2026/html/Gedik_Learning_Where_to_Look_and_How_to_Judge_Resolution-agnostic_Image_CVPR_2026_paper.html) <br> | CVPR | 2026-06 | [Github](https://github.com/hakan-emre-gedik/ReLIQS) |
| ![Star][s27] <br> [**LEIQ-Assessor: Multi-dimensional Quality Assessment of Low-light Enhanced Images via Multi-task Learning**](https://doi.org/10.1109/qomex69967.2026.11618385) <br> | QoMEX | 2026-06 | [Github](https://github.com/sunwei925/LEIQ-Assessor) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) <br> | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) <br> | arXiv | 2026-06 | - |
| ![Star][s16] <br> [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) <br> | NeurIPS | 2026-06 | [Github](https://github.com/narthchin/Tool-IQA) |
| ![Star][s75] <br> [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) <br> | NeurIPS | 2026-06 | [Github](https://github.com/nianbai006/SDG) |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) <br> | ICML | 2026-07 | - |
| [**CompressedVQA-AEV: Full-Reference and No-Reference Quality Assessment Models for Asymmetric Encoded Videos**](https://arxiv.org/abs/2607.04606) <br> | arXiv | 2026-07 | [Project](https://github.com/sunwei925/CompressedVQA-AEV) |
| ![Star][s104] <br> [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) <br> | arXiv | 2026-07 | [Github](https://github.com/sunwei925/DroneIQA-VLE) |
| ![Star][s76] <br> [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) <br> | ECCV | 2026-07 | [Github](https://github.com/zibuyu-02/IQA-T1) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://doi.org/10.1109/tcsvt.2026.3716410) <br> | TCSVT | 2026-07 | - |
| [**Scientific Image Quality Assessment via Multi-modal Retrieval-Augmented Generation**](https://doi.org/10.1109/icmew69720.2026.11720711) <br> | ICMEW | 2026-07 | [HuggingFace](https://huggingface.co/datasets/SIQA/TrainSet) |
| [**SpatialQ: Understanding 3D Gaussian Splatting Scene Quality via Visual-based MLLM**](https://arxiv.org/abs/2607.26595) <br> | arXiv | 2026-07 | - |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) <br> | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| ![Star](https://img.shields.io/github/stars/LQAMEI/ACL-IQA.svg?style=social&label=Star) <br> [**Bridging Adversarial and Collaborative Learning for AI-Generated Image Quality Assessment**](https://doi.org/10.1109/TIP.2026.3728608) <br> | TIP | 2026-08 | [Github](https://github.com/LQAMEI/ACL-IQA) |
| ![Star][s137] <br> [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) <br> | AAAI | 2026-08 | [Github](https://github.com/jyfu-vcl/CodecArena_public) |
| ![Star][s18] <br> [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) <br> | arXiv | 2026-08 | [Github](https://github.com/jzhws/LLaVA-Assessor) |
| ![Star][s138] <br> [**MR-IQA-2: Faithful Image Quality Reflection via Fine-Grained Credit Assignment**](https://arxiv.org/abs/2608.18579) <br> | arXiv | 2026-08 | [Github](https://github.com/RobinY99/MR-IQA-2) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) <br> | arXiv | 2026-08 | - |
| [**An Evolutionary Agentic Approach for Open-ended Image Quality Perception**](https://arxiv.org/abs/2609.22942) <br> | arXiv | 2026-09 | [Project](https://github.com/2kxx/PACE) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) <br> | arXiv | 2026-09 | - |
| ![Star][s124] <br> [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) <br> | arXiv | 2026-10 | [Github](https://github.com/lolo123-123/VGCap) |
| [**Explicit Regional Representations For Video Quality Assessment**](https://arxiv.org/abs/2610.36978) <br> | arXiv | 2026-10 | - |
| [**Of Chains and Gains: What Reinforcement Learning changes on Reasoning-based Image Quality Assessment**](https://arxiv.org/abs/2610.33203) <br> | arXiv | 2026-10 | - |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) <br> | arXiv | 2026-10 | - |
| ![Star][s254] <br> [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) <br> | arXiv | 2026-10 | [Github](https://github.com/dhryougit/Hallucination-Assessment) |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) <br> | arXiv | 2026-11 | - |
| ![Star](https://img.shields.io/github/stars/TrustUIQA/TrustUIQA.svg?style=social&label=Star) <br> [**Do Underwater Image Quality Metrics Agree with Human Perception? A Benchmark with Human Choices, Simple Edits and Generative Drift**](https://arxiv.org/abs/2611.18429) <br> | WACV WS (WVAQ) | 2026-11 | [Github](https://github.com/TrustUIQA/TrustUIQA) |
| ![Star][s19] <br> [**HIFC-IQA: Train-Free Cross-Domain Image Quality Assessment via Dual-Process Cognition**](https://neurips.cc/virtual/2026/poster/149761) <br> | NeurIPS | 2026-11 | [Github](https://github.com/Hitly3015/HIFC-IQA) |
| [**Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit**](https://arxiv.org/abs/2611.22564) <br> | arXiv | 2026-11 | - |
| ![Star][s107] <br> [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/agentic-ct-iqa) |
| [**NightIQA: A Comprehensive Dataset and Benchmark for MLLM-Based Nighttime Image Quality Assessment**](https://arxiv.org/abs/2611.04811) <br> | WACV | 2026-11 | - |
| [**Zero-Shot Benchmarking of Unified Multimodal Models for Shallow-Water UAV Image Distortion Assessment and Restoration**](https://arxiv.org/abs/2611.09740) <br> | arXiv | 2026-11 | - |
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) <br> | arXiv | 2026-12 | - |
| [**Boosting Continual Blind Image Quality Assessment with Distribution-Guided Mixture-of-Experts Adapters**](https://arxiv.org/abs/2612.24309) <br> | arXiv | 2026-12 | - |
| [**Make blind image quality assessment versatile via learning text-general prompts and dataset-specific prototypes**](https://arxiv.org/abs/2612.22295) <br> | arXiv | 2026-12 | - |

##### <a id="232-training-losses-and-data-selection">2.3.2 Training losses and data selection</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/Ysz2022/NeRCo.svg?style=social&label=Star) <br> [**Implicit neural representation for cooperative low-light image enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Yang_Implicit_Neural_Representation_for_Cooperative_Low-light_Image_Enhancement_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/Ysz2022/NeRCo) |
| ![Star][s28] <br> [**Iterative Prompt Learning for Unsupervised Backlit Image Enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Liang_Iterative_Prompt_Learning_for_Unsupervised_Backlit_Image_Enhancement_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/ZhexinLiang/CLIP-LIT) |
| [**CLIP Guided Image-perceptive Prompt Learning for Image Enhancement**](https://arxiv.org/abs/2311.03943) <br> | arXiv | 2023-11 | - |
| ![Star][s255] <br> [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) <br> | arXiv | 2023-11 | [Github](https://github.com/allenai/satlas-super-resolution) |
| ![Star][s30] <br> [**Low-light Image Enhancement via CLIP-Fourier Guided Wavelet Diffusion**](https://doi.org/10.1145/3764933) <br> | TOMM | 2024-01 | [Github](https://github.com/hejh8/CFWD) |
| ![Star][s256] <br> [**Infrared and Visible Image Fusion with Language-Driven Loss in CLIP Embedding Space**](https://doi.org/10.1145/3746027.3755182) <br> | ACM MM | 2024-02 | [Github](https://github.com/wyhlaowang/LDFusion) |
| ![Star][s111] <br> [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://doi.org/10.1109/bibm62325.2024.10822519) <br> | BIBM | 2024-03 | [Github](https://github.com/hao1635/LEDA) |
| ![Star][s159] <br> [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) <br> | CVPR | 2024-04 | [Github](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| ![Star](https://img.shields.io/github/stars/Atmyre/RAVE.svg?style=social&label=Star) <br> [**RAVE: Residual vector embedding for CLIP-guided backlit image enhancement**](https://doi.org/10.1007/978-3-031-72986-7_24) <br> | ECCV | 2024-04 | [Github](https://github.com/Atmyre/RAVE) |
| [**Unsupervised Image Prior via Prompt Learning and CLIP Semantic Guidance for Low-Light Image Enhancement**](https://doi.org/10.1109/cvprw63382.2024.00604) <br> | CVPRW | 2024-05 | [Project](https://github.com/igor-morawski/NTIRE24) |
| ![Star][s257] <br> [**Cycle contrastive adversarial learning with structural consistency for unsupervised high-quality image deraining transformer**](https://doi.org/10.1016/j.neunet.2024.106428) <br> | Neural Networks | 2024-06 | [Github](https://github.com/ChenzhaoNju/CCLGAN) |
| ![Star][s257] <br> [**Cycle Contrastive Adversarial Learning for Unsupervised image Deraining**](https://arxiv.org/abs/2407.11750) <br> | arXiv | 2024-07 | [Github](https://github.com/ChenzhaoNju/CCLGAN) |
| ![Star][s227] <br> [**HazeCLIP: Towards Language Guided Real-World Image Dehazing**](https://doi.org/10.1109/icassp49660.2025.10889509) <br> | ICASSP | 2024-07 | [Github](https://github.com/Troivyn/HazeCLIP) |
| ![Star][s33] <br> [**Perceive-IR: Learning to Perceive Degradation Better for All-in-One Image Restoration**](https://doi.org/10.1109/tip.2025.3566300) <br> | TIP | 2024-08 | [Github](https://github.com/House-yuyu/Perceive-IR) |
| ![Star](https://img.shields.io/github/stars/satoshi-kosugi/PG-IA-NILUT.svg?style=social&label=Star) <br> [**Prompt-Guided Image-Adaptive Neural Implicit Lookup Tables for Interpretable Image Enhancement**](https://doi.org/10.1145/3664647.3680743) <br> | ACM MM | 2024-08 | [Github](https://github.com/satoshi-kosugi/PG-IA-NILUT) |
| [**Triplane-Smoothed Video Dehazing with CLIP-Enhanced Generalization**](https://link.springer.com/article/10.1007/s11263-024-02161-0) <br> | IJCV | 2024-08 | - |
| ![Star][s34] <br> [**Contourlet Residual for Prompt Learning Enhanced Infrared Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/391_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/hey-it-s-me/CoRPLE) |
| ![Star][s35] <br> [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/jiaqixuac/WResVLM) |
| ![Star][s165] <br> [**DreamClear: High-Capacity Real-World Image Restoration with Privacy-Safe Dataset Curation**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6452474601429509f3035dc81c233226-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/shallowdream204/DreamClear) |
| ![Star][s236] <br> [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://doi.org/10.1145/3696409.3700178) <br> | MMAsia | 2024-10 | [Github](https://github.com/wangzrk/LMHaze) |
| ![Star][s166] <br> [**AnyEdit: Mastering Unified High-Quality Image Editing for Any Idea**](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_AnyEdit_Mastering_Unified_High-Quality_Image_Editing_for_Any_Idea_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/ZJU4EmbodiedAI/AnyEdit) |
| ![Star][s36] <br> [**Leveraging Content and Context Cues for Low-Light Image Enhancement**](https://doi.org/10.1109/tmm.2025.3543047) <br> | TMM | 2024-12 | [Github](https://github.com/igor-morawski/tmm-sem) |
| ![Star][s173] <br> [**RAP-SR: RestorAtion Prior Enhancement in Diffusion Models for Realistic Image Super-Resolution**](https://doi.org/10.1609/aaai.v39i7.32832) <br> | AAAI | 2024-12 | [Github](https://github.com/W-JG/RAP-SR) |
| ![Star](https://img.shields.io/github/stars/hejh8/CycleRDM.svg?style=social&label=Star) <br> [**Unified Image Restoration and Enhancement: Degradation Calibrated Cycle Reconstruction Diffusion Model**](https://doi.org/10.1016/j.patcog.2025.112073) <br> | PR | 2024-12 | [Github](https://github.com/hejh8/CycleRDM) |
| ![Star][s37] <br> [**Unveiling the Underwater World: CLIP Perception Model-Guided Underwater Image Enhancement**](https://doi.org/10.1016/j.patcog.2025.111395) <br> | PR | 2025-01 | [Github](https://github.com/Ave001025/UIE_CLIP) |
| [**CLIP-Optimized Multimodal Image Enhancement via ISP-CNN Fusion for Coal Mine IoVT Under Uneven Illumination**](https://doi.org/10.1109/jiot.2025.3590733) <br> | IoT-J | 2025-02 | - |
| [**CLIP-RestoreX: Restore Image Structure and Perception in Exposure Correction**](https://doi.org/10.1609/aaai.v39i4.32392) <br> | AAAI | 2025-03 | [Project](https://github.com/HXDreamChaser/CLIP-RestoreX) |
| ![Star][s174] <br> [**Instruct-CLIP: Improving Instruction-Guided Image Editing with Automated Data Refinement Using Contrastive Learning**](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Instruct-CLIP_Improving_Instruction-Guided_Image_Editing_with_Automated_Data_Refinement_Using_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/SherryXTChen/Instruct-CLIP) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | - |
| [**Controlling vision-language model for enhancing image restoration**](https://doi.org/10.1016/j.imavis.2025.105538) <br> | IVC | 2025-04 | - |
| [**DeepSPG: Exploring Deep Semantic Prior Guidance for Low-light Image Enhancement with Multimodal Learning**](https://doi.org/10.1145/3731715.3733302) <br> | ICMR | 2025-04 | - |
| ![Star][s178] <br> [**DreamFuse: Adaptive Image Fusion with Diffusion Transformer**](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_DreamFuse_Adaptive_Image_Fusion_with_Diffusion_Transformer_ICCV_2025_paper.html) <br> | ICCV | 2025-04 | [Github](https://github.com/LL3RD/DreamFuse-Code) |
| [**CLIP-aware Domain-Adaptive Super-Resolution**](https://link.springer.com/article/10.1007/s00530-025-01849-8) <br> | Multimedia Systems | 2025-05 | - |
| ![Star][s39] <br> [**UDAN-CLIP: Diffusion attention network with contrastive language-image joint learning for underwater image enhancement**](https://doi.org/10.1016/j.patcog.2026.113573) <br> | PR | 2025-05 | [Github](https://github.com/BRAIN-Lab-AI/UDAN-CLIP) |
| [**One-Step Diffusion-based Real-World Image Super-Resolution with Visual Perception Distillation**](https://doi.org/10.1016/j.neucom.2026.133066) <br> | Neurocomputing | 2025-06 | - |
| ![Star][s126] <br> [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) <br> | CVPR | 2025-06 | [Github](https://github.com/alexlai2860/SnowMaster) |
| ![Star][s182] <br> [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) <br> | ICLR | 2025-06 | [Github](https://github.com/cvlab-kaist/TAIR) |
| ![Star][s127] <br> [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://doi.org/10.1609/aaai.v40i15.38285) <br> | AAAI | 2025-06 | [Github](https://github.com/xuanyuzhang21/VQ-Insight) |
| ![Star][s185] <br> [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/wangsen99/GEFU) |
| ![Star][s217] <br> [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://doi.org/10.1109/trpms.2025.3638141) <br> | TRPMS | 2025-07 | [Github](https://github.com/hao1635/LangMamba) |
| [**Transformer-based infrared and visible image fusion with language-driven loss**](https://doi.org/10.1504/ijahuc.2025.147567) <br> | IJAHUC | 2025-07 | - |
| ![Star][s40] <br> [**When Schrödinger Bridge Meets Real-World Image Dehazing with Unpaired Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Lan_When_Schrodinger_Bridge_Meets_Real-World_Image_Dehazing_with_Unpaired_Training_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/ywxjm/DehazeSB) |
| [**Enhancing Image Deraining Through VLM-Based Data Refinement and Classification**](https://doi.org/10.1109/icip55913.2025.11084283) <br> | ICIP | 2025-08 | - |
| [**TextMEF: Text-guided Prompt Learning for Multi-exposure Image Fusion**](https://www.ijcai.org/proceedings/2025/175) <br> | IJCAI | 2025-08 | - |
| ![Star][s250] <br> [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TIGER-AI-Lab/EditReward) |
| [**WeatherCycle: Unpaired Multi-Weather Restoration via Color Space Decoupled Cycle Learning**](https://doi.org/10.1109/tcsvt.2026.3651329) <br> | TCSVT | 2025-09 | - |
| ![Star][s191] <br> [**Learning an Image Editing Model without Image Editing Pairs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b4995cbd0b7f6a1a366ee65f9c4b02ac-Abstract-Conference.html) <br> | ICLR | 2025-10 | [Github](https://github.com/nupurkmr9/npedit) |
| ![Star][s258] <br> [**Pico-Banana-400K: A Large-Scale Dataset for Text-Guided Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Qian_Pico-Banana-400K_A_Large-Scale_Dataset_for_Text-Guided_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2025-10 | [Github](https://github.com/apple-aiml-research/pico-banana-400k) |
| ![Star][s94] <br> [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://doi.org/10.1609/aaai.v40i7.37451) <br> | AAAI | 2025-11 | [Github](https://github.com/Jiabo-Liu/CLIPPan) |
| [**On the Utility of Foundation Models for Fast MRI: Vision-Language-Guided Image Reconstruction**](https://doi.org/10.1002/mrm.70374) <br> | Magn. Reson. Med. | 2025-11 | - |
| [**Noise-Resilient Low-Light Image Enhancement with CLIP Guidance and Pixel-Reordering Subsampling**](https://www.mdpi.com/2079-9292/14/24/4839) <br> | Electronics | 2025-12 | - |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://doi.org/10.1109/ICASSP55912.2026.11462118) <br> | ICASSP | 2026-01 | - |
| ![Star][s43] <br> [**S3-CLIP: Video Super Resolution for Person-ReID**](https://doi.org/10.1109/wacvw68408.2026.00174) <br> | WACVW | 2026-01 | [Github](https://github.com/TomasDelaney/S3-CLIP) |
| [**DLPFusion: Natural Language Prompted Infrared and Visible Image Fusion in Drone Scenarios**](https://doi.org/10.1007/s11036-026-02495-8) <br> | Mobile Networks and Applications | 2026-02 | - |
| ![Star](https://img.shields.io/github/stars/fengyang1399-pixel/IQPIR.svg?style=social&label=Star) <br> [**Beyond Ground-Truth: Leveraging Image Quality Priors for Real-World Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Xiao_Beyond_Ground-Truth_Leveraging_Image_Quality_Priors_for_Real-World_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/fengyang1399-pixel/IQPIR) |
| ![Star][s201] <br> [**Diff-MEF: Cross-Modal Diffusion Framework With Text Prompts and Semantic Perception for Multi-Exposure Image Fusion**](https://doi.org/10.1109/tip.2026.3674682) <br> | TIP | 2026-03 | [Github](https://github.com/hanna-xu/Diff-MEF) |
| ![Star](https://img.shields.io/github/stars/fengyang1399-pixel/QualiTeacher.svg?style=social&label=Star) <br> [**QualiTeacher: Quality-Conditioned Pseudo-labeling for Real-World Image Restoration**](https://doi.org/10.1007/978-3-032-37556-8_9) <br> | ECCV | 2026-03 | [Github](https://github.com/fengyang1399-pixel/QualiTeacher) |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://doi.org/10.1016/j.sigpro.2026.110590) <br> | Signal Processing | 2026-03 | - |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2026-04 | - |
| ![Star][s238] <br> [**Degradation-Resistant Infrared-Visible Image Fusion With Auto-Generated Textual Objectives and Embedded Contrastive Learning**](https://doi.org/10.1109/tits.2026.3691773) <br> | T-ITS | 2026-05 | [Github](https://github.com/wyhlaowang/AutoFuse) |
| ![Star][s208] <br> [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) <br> | arXiv | 2026-05 | [Github](https://github.com/PolyU-VCLab/GGT-100K) |
| ![Star][s256] <br> [**Infrared and Visible Image Fusion With Language-Driven Loss and Knowledge Distillation**](https://doi.org/10.1109/tnnls.2026.3688448) <br> | TNNLS | 2026-05 | [Github](https://github.com/wyhlaowang/LDFusion) |
| [**Leveraging Text-Modulated Semantic Guidance for Low-Light Endoscopic Image Enhancement**](https://doi.org/10.1109/tmi.2026.3694909) <br> | TMI | 2026-05 | - |
| ![Star][s134] <br> [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) <br> | NeurIPS | 2026-05 | [Github](https://github.com/xsyshuishui/Opera) |
| [**VLM-driven fine-grained semantic regularization for low-light image enhancement**](https://doi.org/10.1007/s00530-026-02307-9) <br> | Multimedia Systems | 2026-05 | [Project](https://github.com/zixuans98/LLIE-cmsr) |
| ![Star][s259] <br> [**Follow-Your-Preference++: Rethinking Preference Alignment for Image Inpainting**](https://arxiv.org/abs/2606.03216) <br> | arXiv | 2026-06 | [Github](https://github.com/shenytzzz/Follow-Your-Preference) |
| ![Star][s246] <br> [**InstantRetouch: Efficient and High-Fidelity Instruction-Guided Image Retouching with Bilateral Space**](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_InstantRetouch_Efficient_and_High-Fidelity_Instruction-Guided_Image_Retouching_with_Bilateral_Space_CVPR_2026_paper.html) <br> | CVPR | 2026-06 | [Github](https://github.com/OpenImagingLab/InstantRetouch) |
| [**Language-Assisted Super-Resolution from Real-World Low-Resolution Patches**](https://arxiv.org/abs/2606.31363) <br> | arXiv | 2026-06 | - |
| ![Star][s105] <br> [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://doi.org/10.1109/jiot.2026.3711070) <br> | IoT-J | 2026-07 | [Github](https://github.com/liujianpu/PTFuse) |
| ![Star](https://img.shields.io/github/stars/lizhangray/TGZID.svg?style=social&label=Star) <br> [**Text-Guided Zero-Shot Image Dehazing**](https://doi.org/10.1109/icme66108.2026.11791524) <br> | ICME | 2026-07 | [Github](https://github.com/lizhangray/TGZID) |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) <br> | arXiv | 2026-08 | - |
| [**UBLLIE: Unified Backlight and Low-Light Image Enhancement**](https://arxiv.org/abs/2608.04429) <br> | arXiv | 2026-08 | [Project](https://github.com/Yassmin-Yassin/UBLLIE) |
| [**After a Decade: Bringing Shadow Removal into the Real World with Agentic Training Data**](https://arxiv.org/abs/2609.38607) <br> | arXiv | 2026-09 | - |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) <br> | NeurIPS | 2026-09 | - |
| ![Star][s212] <br> [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://doi.org/10.1007/978-3-032-37490-5_32) <br> | ECCV | 2026-09 | [Github](https://github.com/DragonisCV/EyeControl) |
| [**EvoASF: Text guided evolutionary adaptive fusion for human preference aligned infrared visible image fusion**](https://doi.org/10.1016/j.knosys.2026.117087) <br> | Knowledge-Based Systems | 2026-09 | - |
| [**AstraSR: Real-World Thermal Super-Resolution with GPT-6 Astra**](https://arxiv.org/abs/2610.05910) <br> | arXiv | 2026-10 | - |
| ![Star][s260] <br> [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) <br> | arXiv | 2026-10 | [Github](https://github.com/vivo/BluePixel) |
| [**TGSR: Text-Grounded Diffusion for Faithful Image Super-Resolution**](https://arxiv.org/abs/2610.14281) <br> | arXiv | 2026-10 | - |
| ![Star][s254] <br> [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) <br> | arXiv | 2026-10 | [Github](https://github.com/dhryougit/Hallucination-Assessment) |
| [**An Efficient Training Paradigm for Image Restoration via Improved Fréchet Loss**](https://arxiv.org/abs/2611.20805) <br> | arXiv | 2026-11 | - |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) <br> | arXiv | 2026-11 | - |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) <br> | arXiv | 2026-11 | - |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) <br> | arXiv | 2026-11 | - |
| ![Star][s240] <br> [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) <br> | NeurIPS | 2026-11 | [Github](https://github.com/ChenDoubleJ/V2VFusion) |
| [**Behavior-Aligned Embodied Visual Restoration for Vision-Language-Action Models in Smoke-Obscured Environments**](https://arxiv.org/abs/2612.10315) <br> | arXiv | 2026-12 | [Project](https://github.com/QianfengY/SmokeVLA) |

##### <a id="233-rewards-in-training">2.3.3 Rewards in training</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s125] <br> [**StylerDALLE: Language-Guided Style Transfer Using a Vector-Quantized Tokenizer of a Large-Scale Generative Model**](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_StylerDALLE_Language-Guided_Style_Transfer_Using_a_Vector-Quantized_Tokenizer_of_a_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/zipengxuc/StylerDALLE) |
| [**Prompt-Guided Region-Adaptive Enhancement for Aesthetic Low-Light Imaging**](https://doi.org/10.1007/978-981-95-5702-8_37) <br> | PRCV | 2025-03 | - |
| ![Star][s58] <br> [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/LYL1015/JarvisIR) |
| ![Star][s90] <br> [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) <br> | NeurIPS | 2025-05 | [Github](https://github.com/bryanswkim/Chain-of-Zoom) |
| [**CURVE: CLIP-Utilized Reinforcement Learning for Visual Image Enhancement via Simple Image Processing**](https://doi.org/10.1109/ICIP55913.2025.11084545) <br> | ICIP | 2025-05 | - |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| [**Hallucination Score: Towards Mitigating Hallucinations in Generative Image Super-Resolution**](https://arxiv.org/abs/2507.14367) <br> | arXiv | 2025-07 | - |
| [**Enhancing Blind Face Restoration through Online Reinforcement Learning**](https://arxiv.org/abs/2509.23339) <br> | arXiv | 2025-09 | - |
| [**Enhancing Diffusion-based Restoration Models via Difficulty-Adaptive Reinforcement Learning with IQA Reward**](https://arxiv.org/abs/2511.01645) <br> | arXiv | 2025-11 | - |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) <br> | arXiv | 2025-11 | - |
| ![Star][s130] <br> [**UniGen-1.5: Enhancing Image Generation and Editing through Reward Unification in RL**](https://openaccess.thecvf.com/content/CVPR2026/html/Tian_UniGen-1.5_Enhancing_Image_Generation_and_Editing_through_Reward_Unification_in_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/apple-aiml-research/ml-unigen) |
| ![Star][s131] <br> [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) <br> | ECCV | 2025-12 | [Github](https://github.com/JIA-Lab-research/RePlan) |
| [**Restore-R1: Efficient Image Restoration Agents via Reinforcement Learning with Multimodal LLM Perceptual Feedback**](https://openaccess.thecvf.com/content/CVPR2026F/html/Lu_Restore-R1_Efficient_Image_Restoration_Agents_via_Reinforcement_Learning_with_Multimodal_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-12 | - |
| ![Star][s198] <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| ![Star][s133] <br> [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) <br> | ICML | 2026-02 | [Github](https://github.com/langmanbusi/CoCoEdit) |
| ![Star][s98] <br> [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) <br> | ECCV | 2026-03 | [Github](https://github.com/IntMeGroup/EditHF) |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) <br> | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2026-04 | - |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) <br> | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| ![Star][s207] <br> [**Fusion in Your Way: Aligning Image Fusion with Heterogeneous Demands via Direct Preference Optimization**](https://openaccess.thecvf.com/content/CVPR2026/html/Su_Fusion_in_Your_Way_Aligning_Image_Fusion_with_Heterogeneous_Demands_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/suweijian1996/DPOFusion) |
| ![Star][s134] <br> [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) <br> | NeurIPS | 2026-05 | [Github](https://github.com/xsyshuishui/Opera) |
| ![Star][s135] <br> [**Stable-Layers: Fine-Tuning Image Layer Decomposition Models with VLM-Scored Reinforcement Learning**](https://arxiv.org/abs/2605.30257) <br> | arXiv | 2026-05 | [Github](https://github.com/Stability-AI/Stable-Layers) |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) <br> | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) <br> | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| ![Star][s136] <br> [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) <br> | ICML | 2026-06 | [Github](https://github.com/PolyX-Research/Robust-U1) |
| ![Star][s75] <br> [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) <br> | NeurIPS | 2026-06 | [Github](https://github.com/nianbai006/SDG) |
| [**EvoASF: Text guided evolutionary adaptive fusion for human preference aligned infrared visible image fusion**](https://doi.org/10.1016/j.knosys.2026.117087) <br> | Knowledge-Based Systems | 2026-09 | - |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) <br> | arXiv | 2026-09 | - |
| ![Star][s260] <br> [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) <br> | arXiv | 2026-10 | [Github](https://github.com/vivo/BluePixel) |
| [**PrismRestore: A Compact Restoration Toolbox for Agentic Image Restoration**](https://arxiv.org/abs/2611.24915) <br> | arXiv | 2026-11 | - |
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) <br> | arXiv | 2026-12 | - |

##### <a id="234-selection-and-feedback-at-inference">2.3.4 Selection and feedback at inference</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s157] <br> [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://doi.org/10.1609/aaai.v39i7.32797) <br> | AAAI | 2024-04 | [Github](https://github.com/Sealical/anywhere-multi-agent) |
| ![Star][s31] <br> [**Underwater image enhancement by diffusion model with customized CLIP-classifier**](https://doi.org/10.1016/j.patcog.2025.112232) <br> | PR | 2024-05 | [Github](https://github.com/OUCVisionGroup/CLIP-UIE) |
| [**EditScribe: Non-Visual Image Editing with Natural Language Verification Loops**](https://doi.org/10.1145/3663548.3675599) <br> | ASSETS | 2024-08 | - |
| ![Star][s86] <br> [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Github](https://github.com/Kaiwen-Zhu/AgenticIR) |
| ![Star][s261] <br> [**Chat2SVG: Vector Graphics Generation with Large Language Models and Image Diffusion Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Chat2SVG_Vector_Graphics_Generation_with_Large_Language_Models_and_Image_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/kingnobro/Chat2SVG) |
| ![Star][s170] <br> [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://doi.org/10.1609/aaai.v39i6.32651) <br> | AAAI | 2024-11 | [Github](https://github.com/speedster01mct/Image-Regeneration) |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-03 | - |
| [**Multi-Agent Image Restoration**](https://doi.org/10.1007/s11263-026-02792-5) <br> | IJCV | 2025-03 | - |
| ![Star][s180] <br> [**Enabling Instructional Image Editing with In-Context Generation in Large Scale Diffusion Transformer**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb7b55efe349d67ff3ac244aa1ae49d7-Abstract-Conference.html) <br> | NeurIPS | 2025-04 | [Github](https://github.com/River-Zhang/ICEdit) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) <br> | arXiv | 2025-04 | - |
| [**Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_Intelligent_Photo_Retouching_with_Language_Model-Based_Artist_Agents_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-05 | - |
| ![Star](https://img.shields.io/github/stars/yuanzhengthu/LLM4UnderwaterRobot.svg?style=social&label=Star) <br> [**LEGO: LLM-enhanced genetic optimization for underwater robot image restoration**](https://doi.org/10.1016/j.patcog.2025.111782) <br> | PR | 2025-05 | [Github](https://github.com/yuanzhengthu/LLM4UnderwaterRobot) |
| [**Leveraging Vision-Language Models to Select Trustworthy Super-Resolution Samples Generated by Diffusion Models**](https://doi.org/10.1109/tcsvt.2025.3585092) <br> | TCSVT | 2025-06 | - |
| ![Star][s237] <br> [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) <br> | NeurIPS | 2025-07 | [Github](https://github.com/taco-group/4KAgent) |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) <br> | arXiv | 2025-08 | - |
| ![Star][s189] <br> [**Dynamic VLM-Guided Negative Prompting for Diffusion Models**](https://ailab.kaist.ac.kr/papers/pdfs/NeurIPSWS2025.pdf) <br> | NeurIPSW | 2025-10 | [Github](https://github.com/KAIST-AILab/VL-DNP) |
| ![Star][s262] <br> [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) <br> | arXiv | 2025-10 | [Github](https://github.com/HerzogFL/VisPainter) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://doi.org/10.1109/jstsp.2025.3627128) <br> | JSTSP | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) <br> | ECCV | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) <br> | arXiv | 2025-11 | - |
| [**Test-Time Preference Optimization for Image Restoration**](https://doi.org/10.1609/aaai.v40i8.37520) <br> | AAAI | 2025-11 | [Project](https://github.com/lbc12345/TTPO) |
| ![Star][s197] <br> [**FreeInpaint: Tuning-free Prompt Alignment and Visual Rationality Enhancement in Image Inpainting**](https://doi.org/10.1609/aaai.v40i6.42420) <br> | AAAI | 2025-12 | [Github](https://github.com/CharlesGong12/FreeInpaint) |
| [**Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)**](https://arxiv.org/abs/2603.16967) <br> | AAAI | 2026-03 | - |
| ![Star][s100] <br> [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/saic-fi/RAR) |
| ![Star][s206] <br> [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) <br> | arXiv | 2026-04 | [Github](https://github.com/KlingAIResearch/ATR) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) <br> | AAAI | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| ![Star][s72] <br> [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/NothingIknow/VLM-CC) |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) <br> | arXiv | 2026-06 | - |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) <br> | ECCV | 2026-06 | - |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) <br> | arXiv | 2026-07 | - |
| ![Star][s263] <br> [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) <br> | arXiv | 2026-07 | [Github](https://github.com/drdecurto/LLMforge) |
| ![Star][s77] <br> [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) <br> | ASME IDETC/CIE | 2026-07 | [Github](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**DARD: Zero-Shot Degradation-Aware Retinex-Guided Diffusion for Low-Light Image Enhancement**](https://doi.org/10.1109/tcsvt.2026.3735712) <br> | TCSVT | 2026-08 | - |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) <br> | arXiv | 2026-08 | - |
| [**Domain-Grounded Candidate Selection for Agentic Image Editing: A Shadow Removal Case**](https://arxiv.org/abs/2608.06075) <br> | arXiv | 2026-08 | - |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) <br> | arXiv | 2026-09 | - |
| ![Star][s260] <br> [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) <br> | arXiv | 2026-10 | [Github](https://github.com/vivo/BluePixel) |
| ![Star][s239] <br> [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) <br> | arXiv | 2026-10 | [Github](https://github.com/PolyU-VCLab/HarnessIR) |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) <br> | arXiv | 2026-11 | - |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) <br> | arXiv | 2026-11 | - |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) <br> | arXiv | 2026-11 | - |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) <br> | arXiv | 2026-11 | - |
| ![Star][s264] <br> [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/measure-before-you-repair) |
| [**ProtoFusion: Protocol-Guided Prompt Refinement for Generative Infrared and Visible Image Fusion**](https://arxiv.org/abs/2611.02877) <br> | arXiv | 2026-11 | [Project](https://erfect2020.github.io/ProtoFusion/) |
| [**SIR-Agent: Skill-Augmented Image Restoration Agent with Recursive Self-Improvement**](https://arxiv.org/abs/2611.27285) <br> | arXiv | 2026-11 | - |
| ![Star][s214] <br> [**HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration**](https://neurips.cc/virtual/2026/poster/155031) <br> | NeurIPS | 2026-12 | [Github](https://github.com/SamsungLabs/HalluciText) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) <br> | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |

#### <a id="24-intelligent-controller">2.4 Intelligent Controller</a>

##### <a id="241-tuned-planners">2.4.1 Tuned planners</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s20] <br> [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) <br> | ECCV | 2023-10 | [Github](https://github.com/jiangyitong/AutoDIR) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) <br> | NeurIPS | 2024-07 | - |
| ![Star][s54] <br> [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/SkyworkAI/Vitron) |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-03 | - |
| ![Star][s58] <br> [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/LYL1015/JarvisIR) |
| ![Star][s60] <br> [**MonetGPT: Solving Puzzles Enhances MLLMs' Image Retouching Skills**](https://doi.org/10.1145/3730926) <br> | TOG | 2025-05 | [Github](https://github.com/niladridutt/monetGPT) |
| ![Star][s62] <br> [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) <br> | NeurIPS | 2025-06 | [Github](https://github.com/LYL1015/JarvisArt) |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://doi.org/10.1007/s10278-025-01617-0) <br> | J. Imaging Inform. Med. | 2025-07 | - |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) <br> | arXiv | 2025-11 | - |
| ![Star][s131] <br> [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) <br> | ECCV | 2025-12 | [Github](https://github.com/JIA-Lab-research/RePlan) |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) <br> | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) <br> | ECCV | 2026-03 | - |
| ![Star][s70] <br> [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://doi.org/10.1145/3799902.3811065) <br> | SIGGRAPH | 2026-04 | [Github](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) <br> | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) <br> | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| ![Star][s134] <br> [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) <br> | NeurIPS | 2026-05 | [Github](https://github.com/xsyshuishui/Opera) |
| ![Star][s73] <br> [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) <br> | CVPR Findings | 2026-06 | [Github](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | - |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://doi.org/10.1145/3767308.3836503) <br> | ACM MM | 2026-08 | - |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) <br> | arXiv | 2026-09 | - |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://doi.org/10.1145/3767308.3835726) <br> | ACM MM | 2026-09 | - |
| [**AdaRetouch: An Interleaved Vision-Language Agent for Adaptive Multi-Turn Image Retouching**](https://aclanthology.org/2026.emnlp-main.1565/) <br> | EMNLP | 2026-10 | - |
| ![Star][s80] <br> [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) <br> | arXiv | 2026-10 | [Github](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) <br> | arXiv | 2026-11 | - |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) <br> | arXiv | 2026-11 | - |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) <br> | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) <br> | arXiv | 2026-12 | - |

##### <a id="242-untuned-planners">2.4.2 Untuned planners</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) <br> | arXiv | 2023-11 | - |
| ![Star][s157] <br> [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://doi.org/10.1609/aaai.v39i7.32797) <br> | AAAI | 2024-04 | [Github](https://github.com/Sealical/anywhere-multi-agent) |
| ![Star][s152] <br> [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) <br> | arXiv | 2024-07 | [Github](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| ![Star][s86] <br> [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Github](https://github.com/Kaiwen-Zhu/AgenticIR) |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) <br> | arXiv | 2025-03 | - |
| [**ChatCAD: An MLLM-Guided Framework for Zero-shot CAD Drawing Restoration**](https://doi.org/10.1109/icassp49660.2025.10890248) <br> | ICASSP | 2025-03 | - |
| [**Multi-Agent Image Restoration**](https://doi.org/10.1007/s11263-026-02792-5) <br> | IJCV | 2025-03 | - |
| [**Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_Intelligent_Photo_Retouching_with_Language_Model-Based_Artist_Agents_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-05 | - |
| [**Light as Deception: GPT-driven Natural Relighting Against Vision-Language Pre-training Models**](https://arxiv.org/abs/2505.24227) <br> | arXiv | 2025-05 | - |
| ![Star][s237] <br> [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) <br> | NeurIPS | 2025-07 | [Github](https://github.com/taco-group/4KAgent) |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://doi.org/10.1007/s10278-025-01617-0) <br> | J. Imaging Inform. Med. | 2025-07 | - |
| [**SurgVisAgent: Multimodal Agentic Model for Versatile Surgical Visual Enhancement**](https://arxiv.org/abs/2507.02252) <br> | arXiv | 2025-07 | - |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) <br> | arXiv | 2025-08 | - |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) <br> | CVPRW | 2025-09 | [Project](https://instructvton.github.io/instruct-vton.github.io/) |
| ![Star][s262] <br> [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) <br> | arXiv | 2025-10 | [Github](https://github.com/HerzogFL/VisPainter) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://doi.org/10.1109/jstsp.2025.3627128) <br> | JSTSP | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| ![Star][s231] <br> [**PerTouch: VLM-Driven Agent for Personalized and Semantic Image Retouching**](https://doi.org/10.1609/aaai.v40i4.37264) <br> | AAAI | 2025-11 | [Github](https://github.com/Auroral703/PerTouch) |
| [**Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)**](https://arxiv.org/abs/2603.16967) <br> | AAAI | 2026-03 | - |
| ![Star][s206] <br> [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) <br> | arXiv | 2026-04 | [Github](https://github.com/KlingAIResearch/ATR) |
| [**EvoIR-Agent: Self-Evolving Image Restoration Agentic System via Experience-Driven Learning**](https://arxiv.org/abs/2605.22208) <br> | arXiv | 2026-05 | [Project](https://github.com/rightleft-123/EvoIRAgent) |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) <br> | arXiv | 2026-06 | - |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) <br> | ECCV | 2026-06 | - |
| [**Voice-controlled super-resolution ultrasound imaging and reporting powered by multimodal large language models**](https://doi.org/10.1038/s41746-026-02924-8) <br> | npj Digital Medicine | 2026-06 | - |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) <br> | arXiv | 2026-07 | - |
| ![Star][s265] <br> [**AgenticCADedit: A Stateful, Tool-Mediated Agentic Approach to Multimodal 3D CAD Editing**](https://arxiv.org/abs/2609.29621) <br> | arXiv | 2026-08 | [Github](https://github.com/agenticCADedit/agenticCADedit) |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) <br> | arXiv | 2026-08 | - |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) <br> | arXiv | 2026-08 | - |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) <br> | arXiv | 2026-09 | - |
| [**After a Decade: Bringing Shadow Removal into the Real World with Agentic Training Data**](https://arxiv.org/abs/2609.38607) <br> | arXiv | 2026-09 | - |
| [**Agentic Multimodal Models for Environmental Hyperspectral Unmixing**](https://arxiv.org/abs/2609.01289) <br> | arXiv | 2026-09 | - |
| ![Star][s212] <br> [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://doi.org/10.1007/978-3-032-37490-5_32) <br> | ECCV | 2026-09 | [Github](https://github.com/DragonisCV/EyeControl) |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) <br> | arXiv | 2026-09 | - |
| ![Star][s260] <br> [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) <br> | arXiv | 2026-10 | [Github](https://github.com/vivo/BluePixel) |
| ![Star][s266] <br> [**CADFather: Autonomous CAD Reconstruction through Coordinated Tool Use**](https://arxiv.org/abs/2610.09127) <br> | arXiv | 2026-10 | [Github](https://github.com/kulibinai/cadfather) |
| [**From Static Models to Editable CAD: A Design-Intent-Aware Framework for Reverse Parametrization**](https://arxiv.org/abs/2611.00777) <br> | arXiv | 2026-10 | - |
| ![Star][s239] <br> [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) <br> | arXiv | 2026-10 | [Github](https://github.com/PolyU-VCLab/HarnessIR) |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) <br> | arXiv | 2026-11 | - |
| ![Star][s267] <br> [**Beyond Appearance: Evidence-Guided Programmatic 3D Scene Reconstruction with Agentic Lighting Reasoning**](https://arxiv.org/abs/2611.24565) <br> | arXiv | 2026-11 | [Github](https://github.com/lyf1212/LightHarness_Code) |
| ![Star][s268] <br> [**CoAgent3D: Relation-Guided Cooperative Repair for Agentic 3D Scene Reconstruction**](https://arxiv.org/abs/2611.41251) <br> | arXiv | 2026-11 | [Github](https://github.com/NJU3DV-HumanoidGroup/CoAgent3D) |
| ![Star][s264] <br> [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/measure-before-you-repair) |
| [**SIR-Agent: Skill-Augmented Image Restoration Agent with Recursive Self-Improvement**](https://arxiv.org/abs/2611.27285) <br> | arXiv | 2026-11 | - |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) <br> | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering**](https://arxiv.org/abs/2612.14084) <br> | arXiv | 2026-12 | [Project](https://xupaya.github.io/dragent/) |
| ![Star][s269] <br> [**Mathes: Multi-Agent Tool Harness Framework with Evolving Strategies for Agentic Single-view 3D Reconstruction**](https://arxiv.org/abs/2612.10899) <br> | arXiv | 2026-12 | [Github](https://github.com/adamcwan/mathes) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) <br> | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| [**VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification**](https://arxiv.org/abs/2612.02631) <br> | arXiv | 2026-12 | - |

##### <a id="243-interactive-refinement">2.4.3 Interactive refinement</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) <br> | EMNLP | 2023-03 | - |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) <br> | arXiv | 2023-11 | - |
| ![Star][s226] <br> [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](https://arxiv.org/abs/2311.00571) <br> | arXiv | 2023-11 | [Github](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo) |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) <br> | arXiv | 2024-01 | - |
| [**EditScribe: Non-Visual Image Editing with Natural Language Verification Loops**](https://doi.org/10.1145/3663548.3675599) <br> | ASSETS | 2024-08 | - |
| ![Star][s55] <br> [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/robbyant-research/MagicQuill) |
| [**Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_Intelligent_Photo_Retouching_with_Language_Model-Based_Artist_Agents_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-05 | - |
| ![Star][s231] <br> [**PerTouch: VLM-Driven Agent for Personalized and Semantic Image Retouching**](https://doi.org/10.1609/aaai.v40i4.37264) <br> | AAAI | 2025-11 | [Github](https://github.com/Auroral703/PerTouch) |
| ![Star][s73] <br> [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) <br> | CVPR Findings | 2026-06 | [Github](https://github.com/OpenDFM/Image_Edit_Agent) |

---

### <a id="3-vlm-as-restorer">3. VLM as Restorer</a>

#### <a id="31-discrete-tokens">3.1 Discrete tokens</a>

##### <a id="311-sequential-prediction">3.1.1 Sequential prediction</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**NÜWA-LIP: Language-guided Image Inpainting with Defect-free VQGAN**](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_NUWA-LIP_Language-Guided_Image_Inpainting_With_Defect-Free_VQGAN_CVPR_2023_paper.html) <br> | CVPR | 2022-02 | - |
| ![Star][s110] <br> [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/zh460045050/V2L-Tokenizer) |
| ![Star][s89] <br> [**HealthGPT: A Medical Large Vision-Language Model for Unifying Comprehension and Generation via Heterogeneous Knowledge Adaptation**](https://proceedings.mlr.press/v267/lin25n.html) <br> | ICML | 2025-02 | [Github](https://github.com/ZJU4HealthCare/HealthGPT) |
| ![Star][s57] <br> [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/nonwhy/PURE) |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) <br> | NeurIPS | 2025-06 | - |
| ![Star][s63] <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) <br> | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| ![Star][s74] <br> [**Unified Multimodal Autoregressive Modeling with Shared Context—Visual Tokenizer is Key to Unification**](https://icml.cc/virtual/2026/poster/62086) <br> | ICML | 2026-06 | [Github](https://github.com/ShareLab-SII/UniAR) |

#### <a id="32-continuous-features">3.2 Continuous features</a>

##### <a id="321-sequential-prediction">3.2.1 Sequential prediction</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s113] <br> [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) <br> | arXiv | 2024-05 | [Github](https://github.com/bytetriper/LM4LV) |

##### <a id="322-parallel-prediction">3.2.2 Parallel prediction</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) <br> | arXiv | 2024-06 | - |

##### <a id="323-iterative-prediction">3.2.3 Iterative prediction</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) <br> | ECCV | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| ![Star][s65] <br> [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-12 | [Project](https://github.com/lwq20020127/UARE) |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | - |
| ![Star][s102] <br> [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) <br> | arXiv | 2026-05 | [Github](https://github.com/GeorgeMLP/sketch_edit) |
| ![Star][s136] <br> [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) <br> | ICML | 2026-06 | [Github](https://github.com/PolyX-Research/Robust-U1) |

#### <a id="33-vector-paths">3.3 Vector paths</a>

##### <a id="331-sequential-prediction">3.3.1 Sequential prediction</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s261] <br> [**Chat2SVG: Vector Graphics Generation with Large Language Models and Image Diffusion Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Chat2SVG_Vector_Graphics_Generation_with_Large_Language_Models_and_Image_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/kingnobro/Chat2SVG) |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) <br> | arXiv | 2026-11 | - |

#### <a id="34-supporting-techniques">3.4 Supporting techniques</a>

##### <a id="341-tokenizers">3.4.1 Tokenizers</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s270] <br> [**Taming Transformers for High-Resolution Image Synthesis**](https://openaccess.thecvf.com/content/CVPR2021/html/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.html) <br> | CVPR | 2020-12 | [Github](https://github.com/CompVis/taming-transformers) |
| [**Language Model Beats Diffusion - Tokenizer is key to visual generation**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/036912a83bdbb1fd792baf6532f102d8-Abstract-Conference.html) <br> | ICLR | 2023-10 | - |
| ![Star][s110] <br> [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/zh460045050/V2L-Tokenizer) |
| ![Star](https://img.shields.io/github/stars/mit-han-lab/vila-u.svg?style=social&label=Star) <br> [**VILA-U: a Unified Foundation Model Integrating Visual Understanding and Generation**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e9e140df6de01afb672cb859d203c307-Abstract-Conference.html) <br> | ICLR | 2024-09 | [Github](https://github.com/mit-han-lab/vila-u) |
| ![Star](https://img.shields.io/github/stars/ByteVisionLab/TokenFlow.svg?style=social&label=Star) <br> [**TokenFlow: Unified Image Tokenizer for Multimodal Understanding and Generation**](https://openaccess.thecvf.com/content/CVPR2025/html/Qu_TokenFlow_Unified_Image_Tokenizer_for_Multimodal_Understanding_and_Generation_CVPR_2025_paper.html) <br> | CVPR | 2024-12 | [Github](https://github.com/ByteVisionLab/TokenFlow) |
| [**SemHiTok: A Unified Image Tokenizer via Semantic-Guided Hierarchical Codebook for Multimodal Understanding and Generation**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/49ffa271264808cf500ea528ed8ec9b3-Abstract-Conference.html) <br> | ICLR | 2025-03 | - |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) <br> | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**Rosetta Stone For Unified MLLMs: A Unified Tokenizer to Decipher Understanding and Generation**](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Rosetta_Stone_For_Unified_MLLMs_A_Unified_Tokenizer_to_Decipher_CVPR_2026_paper.html) <br> | CVPR | 2026-06 | - |
| ![Star][s74] <br> [**Unified Multimodal Autoregressive Modeling with Shared Context—Visual Tokenizer is Key to Unification**](https://icml.cc/virtual/2026/poster/62086) <br> | ICML | 2026-06 | [Github](https://github.com/ShareLab-SII/UniAR) |
| [**Studying Image Tokenizers as Visual Languages in Unified Multimodal Models**](https://arxiv.org/abs/2609.09143) <br> | arXiv | 2026-09 | - |

---

### <a id="4-task-and-domain-perspectives">4. Task and Domain Perspectives</a>

#### <a id="41-inpainting-and-completion">4.1 Inpainting and completion</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s139] <br> [**Text-Guided Neural Image Inpainting**](https://doi.org/10.1145/3394171.3414017) <br> | ACM MM | 2020-04 | [Github](https://github.com/idealwhite/TDANet) |
| [**NÜWA-LIP: Language-guided Image Inpainting with Defect-free VQGAN**](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_NUWA-LIP_Language-Guided_Image_Inpainting_With_Defect-Free_VQGAN_CVPR_2023_paper.html) <br> | CVPR | 2022-02 | - |
| ![Star][s271] <br> [**Unbiased Multi-Modality Guidance for Image Inpainting**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5256_ECCV_2022_paper.php) <br> | ECCV | 2022-08 | [Github](https://github.com/yeates/MMT) |
| [**Imagen Editor and EditBench: Advancing and Evaluating Text-Guided Image Inpainting**](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Imagen_Editor_and_EditBench_Advancing_and_Evaluating_Text-Guided_Image_Inpainting_CVPR_2023_paper.html) <br> | CVPR | 2022-12 | - |
| [**SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_SmartBrush_Text_and_Shape_Guided_Object_Inpainting_With_Diffusion_Model_CVPR_2023_paper.html) <br> | CVPR | 2022-12 | - |
| [**Improving Cross-modal Alignment for Text-Guided Image Inpainting**](https://aclanthology.org/2023.eacl-main.250/) <br> | EACL | 2023-01 | - |
| ![Star][s142] <br> [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://doi.org/10.1109/TVCG.2025.3550844) <br> | TVCG | 2023-02 | [Github](https://github.com/yunpeng1998/TextIR) |
| ![Star][s272] <br> [**DiffIR: Efficient Diffusion Model for Image Restoration**](https://openaccess.thecvf.com/content/ICCV2023/html/Xia_DiffIR_Efficient_Diffusion_Model_for_Image_Restoration_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/Zj-BinXia/DiffIR) |
| ![Star][s224] <br> [**Inst-Inpaint: Instructing to Remove Objects with Diffusion Models**](https://doi.org/10.1007/s11263-026-03110-9) <br> | IJCV | 2023-04 | [Github](https://github.com/abyildirim/inst-inpaint) |
| ![Star][s225] <br> [**InNeRF360: Text-Guided 3D-Consistent Object Inpainting on 360-degree Neural Radiance Fields**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InNeRF360_Text-Guided_3D-Consistent_Object_Inpainting_on_360-degree_Neural_Radiance_Fields_CVPR_2024_paper.html) <br> | CVPR | 2023-05 | [Github](https://github.com/IVRL/InNeRF360) |
| ![Star][s145] <br> [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://doi.org/10.1109/icra57147.2024.10611694) <br> | ICRA | 2023-07 | [Github](https://github.com/submagr/RIC) |
| ![Star][s21] <br> [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) <br> | ICLR | 2023-10 | [Github](https://github.com/Algolzw/daclip-uir) |
| [**Magicremover: Tuning-free Text-guided Image inpainting with Diffusion Models**](https://arxiv.org/abs/2310.02848) <br> | arXiv | 2023-10 | [Project](https://github.com/exisas/Magicremover) |
| ![Star][s146] <br> [**Uni-paint: A Unified Framework for Multimodal Image Inpainting with Pretrained Diffusion Model**](https://doi.org/10.1145/3581783.3612200) <br> | ACM MM | 2023-10 | [Github](https://github.com/ysy31415/unipaint) |
| ![Star][s226] <br> [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](https://arxiv.org/abs/2311.00571) <br> | arXiv | 2023-11 | [Github](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo) |
| ![Star][s49] <br> [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) <br> | ECCV | 2023-11 | [Github](https://github.com/JIA-Lab-research/LLMGA) |
| ![Star][s29] <br> [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/open-mmlab/PowerPaint) |
| [**DreamInpainter: Text-Guided Subject-Driven Image Inpainting with Diffusion Models**](https://arxiv.org/abs/2312.03771) <br> | arXiv | 2023-12 | - |
| ![Star][s147] <br> [**HD-Painter: High-Resolution and Prompt-Faithful Text-Guided Image Inpainting with Diffusion Models**](https://iclr.cc/virtual/2025/poster/30867) <br> | ICLR | 2023-12 | [Github](https://github.com/Picsart-AI-Research/HD-Painter) |
| ![Star][s148] <br> [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](https://openreview.net/forum?id=qBTgnk2HAf) <br> | TMLR | 2023-12 | [Github](https://github.com/xvjiarui/IMProv) |
| ![Star][s52] <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| ![Star][s110] <br> [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/zh460045050/V2L-Tokenizer) |
| ![Star][s152] <br> [**BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3014_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/TencentARC/BrushNet) |
| ![Star][s153] <br> [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://doi.org/10.1609/aaai.v39i10.33203) <br> | AAAI | 2024-03 | [Github](https://github.com/zibojia/COCOCO) |
| ![Star][s155] <br> [**MMGInpainting: Multi-Modality Guided Image Inpainting Based on Diffusion Models**](https://doi.org/10.1109/tmm.2024.3382484) <br> | TMM | 2024-03 | [Github](https://github.com/skipper-zc/MMGInpainting) |
| ![Star][s157] <br> [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://doi.org/10.1609/aaai.v39i7.32797) <br> | AAAI | 2024-04 | [Github](https://github.com/Sealical/anywhere-multi-agent) |
| ![Star][s159] <br> [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) <br> | CVPR | 2024-04 | [Github](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| ![Star][s113] <br> [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) <br> | arXiv | 2024-05 | [Github](https://github.com/bytetriper/LM4LV) |
| ![Star][s160] <br> [**PromptFix: You Prompt and We Fix the Photo**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/468c9ec4215e05b6488ac307d377662e-Abstract-Conference.html) <br> | NeurIPS | 2024-05 | [Github](https://github.com/yeates/PromptFix) |
| [**Bimodal text-guided image restoration algorithm**](https://doi.org/10.1145/3687488.3687551) <br> | ICCIR | 2024-06 | - |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) <br> | CVPR | 2024-06 | - |
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) <br> | arXiv | 2024-06 | - |
| [**CLII: Visual-Text Inpainting via Cross-Modal Predictive Interaction**](https://arxiv.org/abs/2407.16204) <br> | arXiv | 2024-07 | - |
| ![Star][s152] <br> [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) <br> | arXiv | 2024-07 | [Github](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| ![Star][s163] <br> [**DAFT-GAN: Dual Affine Transformation Generative Adversarial Network for Text-Guided Image Inpainting**](https://doi.org/10.1145/3664647.3681662) <br> | ACM MM | 2024-08 | [Github](https://github.com/hwidong-kim/DAFT-GAN) |
| ![Star][s164] <br> [**Improving Text-guided Object Inpainting with Semantic Pre-inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6251_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/Nnn-s/CATdiffusion) |
| ![Star][s6] <br> [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) <br> | arXiv | 2024-10 | [Github](https://github.com/shallowdream204/LoRA-IR) |
| ![Star][s167] <br> [**FreeCond: Free Lunch in the Input Conditions of Text-Guided Inpainting**](https://openaccess.thecvf.com/content/WACV2026/html/Hsiao_FreeCond_Free_Lunch_in_the_Input_Conditions_of_Text-Guided_Inpainting_WACV_2026_paper.html) <br> | WACV | 2024-11 | [Github](https://github.com/basiclab/FreeCond) |
| ![Star][s169] <br> [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://doi.org/10.1109/wacv61041.2025.00592) <br> | WACV | 2024-11 | [Github](https://github.com/cilabuniba/i-dream-my-painting) |
| ![Star][s55] <br> [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/robbyant-research/MagicQuill) |
| ![Star][s171] <br> [**BrushEdit: All-In-One Image Inpainting and Editing**](https://doi.org/10.1109/tpami.2026.3695011) <br> | TPAMI | 2024-12 | [Github](https://github.com/TencentARC/BrushEdit) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) <br> | arXiv | 2024-12 | - |
| ![Star][s38] <br> [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/ZhehuiWu/MP-HSIR) |
| [**CTD-inpainting: Towards the Coherence of Text-driven Inpainting with Blended Diffusion**](https://doi.org/10.1016/j.inffus.2025.103163) <br> | Information Fusion | 2025-04 | - |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) <br> | CVPRW | 2025-09 | [Project](https://instructvton.github.io/instruct-vton.github.io/) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) <br> | arXiv | 2025-09 | - |
| ![Star][s188] <br> [**Token Painter: Training-Free Text-Guided Image Inpainting via Mask Autoregressive Models**](https://doi.org/10.1609/aaai.v40i7.37456) <br> | AAAI | 2025-09 | [Github](https://github.com/longtaojiang/Token-Painter) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) <br> | Journal of Multimedia Information System | 2025-09 | - |
| ![Star][s218] <br> [**A structural information-guided cross-modal method for damaged inscription inpainting via vision-language models**](https://doi.org/10.1038/s40494-025-02059-1) <br> | npj Heritage Science | 2025-10 | [Github](https://github.com/liuyunjing0306/CINet) |
| ![Star][s192] <br> [**One Stone with Two Birds: A Null-Text-Null Frequency-Aware Diffusion Models for Text-Guided Image Inpainting**](https://neurips.cc/virtual/2025/poster/119863) <br> | NeurIPS | 2025-10 | [Github](https://github.com/htyjers/NTN-Diff) |
| ![Star][s12] <br> [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Github](https://github.com/Roveer/Patch-Based-Adapter) |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://doi.org/10.1609/aaai.v40i6.42464) <br> | AAAI | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| ![Star][s197] <br> [**FreeInpaint: Tuning-free Prompt Alignment and Visual Rationality Enhancement in Image Inpainting**](https://doi.org/10.1609/aaai.v40i6.42420) <br> | AAAI | 2025-12 | [Github](https://github.com/CharlesGong12/FreeInpaint) |
| ![Star][s232] <br> [**Interaction-Consistent Object Removal via MLLM-Based Reasoning**](https://arxiv.org/abs/2602.01298) <br> | arXiv | 2026-02 | [Github](https://github.com/TainanKyle/REORM) |
| ![Star][s259] <br> [**Follow-Your-Preference++: Rethinking Preference Alignment for Image Inpainting**](https://arxiv.org/abs/2606.03216) <br> | arXiv | 2026-06 | [Github](https://github.com/shenytzzz/Follow-Your-Preference) |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://link.springer.com/article/10.1007/s10462-026-11602-w) <br> | AIR | 2026-06 | - |
| [**SeamEdit: A Black-Box VLM-Agnostic Pipeline for Large-Image Semantic Editing**](https://arxiv.org/abs/2606.13041) <br> | arXiv | 2026-06 | [Project](https://github.com/lvxiangyu11/SeamEdit) |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) <br> | arXiv | 2026-08 | - |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) <br> | arXiv | 2026-11 | - |
| [**ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation**](https://arxiv.org/abs/2612.18421) <br> | arXiv | 2026-12 | - |

#### <a id="42-image-fusion">4.2 Image fusion</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s273] <br> [**Real-MFF: A large realistic multi-focus image dataset with ground truth**](https://discovery.ucl.ac.uk/id/eprint/10106972/7/Xue_1-s2.0-S0167865520303007-main.pdf) <br> | PRL | 2020-03 | [Github](https://github.com/Zancelot/Real-MFF) |
| ![Star][s274] <br> [**U2Fusion: A Unified Unsupervised Image Fusion Network**](https://hanna-xu.github.io/files/TPAMI_U2Fusion.pdf) <br> | TPAMI | 2020-07 | [Github](https://github.com/hanna-xu/U2Fusion) |
| ![Star][s275] <br> [**PIAFusion: A progressive infrared and visible image fusion network based on illumination aware**](https://doi.org/10.1016/j.inffus.2022.03.007) <br> | Information Fusion | 2022-03 | [Github](https://github.com/Linfeng-Tang/PIAFusion) |
| ![Star][s276] <br> [**Target-Aware Dual Adversarial Learning and a Multi-Scenario Multi-Modality Benchmark To Fuse Infrared and Visible for Object Detection**](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) <br> | CVPR | 2022-03 | [Github](https://github.com/JinyuanLiu-CV/TarDAL) |
| ![Star][s277] <br> [**Unsupervised Misaligned Infrared and Visible Image Fusion via Cross-Modality Image Generation and Registration**](https://www.ijcai.org/proceedings/2022/487) <br> | IJCAI | 2022-05 | [Github](https://github.com/wdhudiekou/UMF-CMGR) |
| ![Star][s278] <br> [**ReCoNet: Recurrent Correction Network for Fast and Efficient Multi-Modality Image Fusion**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3864_ECCV_2022_paper.php) <br> | ECCV | 2022-10 | [Github](https://github.com/dlut-dimt/ReCoNet) |
| ![Star][s279] <br> [**CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) <br> | CVPR | 2022-11 | [Github](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) |
| ![Star][s280] <br> [**DDFM: Denoising Diffusion Model for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DDFM_Denoising_Diffusion_Model_for_Multi-Modality_Image_Fusion_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/Zhaozixiang1228/MMIF-DDFM) |
| ![Star][s281] <br> [**MetaFusion: Infrared and Visible Image Fusion via Meta-Feature Embedding From Object Detection**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_MetaFusion_Infrared_and_Visible_Image_Fusion_via_Meta-Feature_Embedding_From_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/wdzhao123/MetaFusion) |
| ![Star][s282] <br> [**MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion**](https://hanna-xu.github.io/files/TPAMI_MURF.pdf) <br> | TPAMI | 2023-06 | [Github](https://github.com/hanna-xu/MURF) |
| [**From Text to Pixels: A Context-Aware Semantic Synergy Solution for Infrared and Visible Image Fusion**](https://arxiv.org/abs/2401.00421) <br> | arXiv | 2023-12 | - |
| ![Star][s149] <br> [**TextFusion: Unveiling the power of textual semantics for controllable image fusion**](https://doi.org/10.1016/j.inffus.2024.102790) <br> | Information Fusion | 2023-12 | [Github](https://github.com/AWCXV/TextFusion) |
| ![Star][s151] <br> [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) <br> | ICML | 2024-02 | [Github](https://github.com/Zhaozixiang1228/IF-FILM) |
| ![Star][s256] <br> [**Infrared and Visible Image Fusion with Language-Driven Loss in CLIP Embedding Space**](https://doi.org/10.1145/3746027.3755182) <br> | ACM MM | 2024-02 | [Github](https://github.com/wyhlaowang/LDFusion) |
| ![Star][s241] <br> [**Text-IF: Leveraging Semantic Text Guidance for Degradation-Aware and Interactive Image Fusion**](https://openaccess.thecvf.com/content/CVPR2024/html/Yi_Text-IF_Leveraging_Semantic_Text_Guidance_for_Degradation-Aware_and_Interactive_Image_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/XunpengYi/Text-IF) |
| ![Star][s283] <br> [**Diff-IF: Multi-modality image fusion via diffusion model with fusion knowledge prior**](https://doi.org/10.1016/j.inffus.2024.102450) <br> | Information Fusion | 2024-05 | [Github](https://github.com/XunpengYi/Diff-IF) |
| ![Star][s228] <br> [**Text-DiFuse: An interactive multi-modal image fusion framework based on text-modulated diffusion model**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45e409b46bebd648e9041a628a1a9964-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/Leiii-Cao/Text-DiFuse) |
| [**MGFusion: a multimodal large language model-guided information perception for infrared and visible image fusion**](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2024.1521603/full) <br> | Front. Neurorobot. | 2024-12 | - |
| ![Star][s235] <br> [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/Linfeng-Tang/ControlFusion) |
| [**Language-Depth Navigated Thermal and Visible Image Fusion**](https://arxiv.org/abs/2503.08676) <br> | arXiv | 2025-03 | - |
| [**MMAIF: Multi-task and Multi-degradation All-in-One for Image Fusion with Language Guidance**](https://openaccess.thecvf.com/content/ICCV2025/html/Cao_MMAIF_Multi-task_and_Multi-degradation_All-in-One_for_Image_Fusion_with_Language_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Project](https://github.com/294coder/MMAIF) |
| ![Star][s175] <br> [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://doi.org/10.1007/s11263-025-02409-3) <br> | IJCV | 2025-03 | [Github](https://github.com/zhaolb4080/MTG-Fusion) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://doi.org/10.1109/icassp49660.2025.10889309) <br> | ICASSP | 2025-03 | - |
| ![Star][s177] <br> [**Distilling Textual Priors From LLM to Efficient Image Fusion**](https://doi.org/10.1109/tcsvt.2025.3626414) <br> | TCSVT | 2025-04 | [Github](https://github.com/Zirconium233/DTPF) |
| ![Star][s178] <br> [**DreamFuse: Adaptive Image Fusion with Diffusion Transformer**](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_DreamFuse_Adaptive_Image_Fusion_with_Diffusion_Transformer_ICCV_2025_paper.html) <br> | ICCV | 2025-04 | [Github](https://github.com/LL3RD/DreamFuse-Code) |
| ![Star][s242] <br> [**Robust Fusion Controller: Degradation-Aware Image Fusion with Fine-Grained Language Instructions**](https://doi.org/10.1609/aaai.v40i15.38240) <br> | AAAI | 2025-04 | [Github](https://github.com/HaoZhang1018/RFC) |
| ![Star][s230] <br> [**OmniFuse: Composite Degradation-Robust Image Fusion with Language-Driven Semantics**](https://doi.org/10.1109/tpami.2025.3568433) <br> | TPAMI | 2025-05 | [Github](https://github.com/HaoZhang1018/OmniFuse) |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://doi.org/10.1145/3731715.3733439) <br> | ICMR | 2025-06 | - |
| [**Textual Semantic Guidance for Infrared and Visible Image Fusion**](https://www.ejournal.org.cn/en/article/doi/10.12263/DZXB.20250906/) <br> | Acta Electronica Sinica | 2025-06 | - |
| [**Vision-Language Model Priors-Driven State Space Model for Infrared-Visible Image Fusion**](https://doi.org/10.1109/lsp.2025.3578250) <br> | SPL | 2025-06 | - |
| ![Star][s184] <br> [**Enhancing infrared-visible image fusion via text-guided adaptive feature integration**](https://doi.org/10.1007/s00530-025-02069-w) <br> | Multimedia Systems | 2025-07 | [Github](https://github.com/VCMHE/TGAF) |
| [**Transformer-based infrared and visible image fusion with language-driven loss**](https://doi.org/10.1504/ijahuc.2025.147567) <br> | IJAHUC | 2025-07 | - |
| ![Star][s186] <br> [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://doi.org/10.1109/tip.2026.3690324) <br> | TIP | 2025-08 | [Github](https://github.com/Feecuin/AWM-Fuse) |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) <br> | arXiv | 2025-08 | - |
| [**TextMEF: Text-guided Prompt Learning for Multi-exposure Image Fusion**](https://www.ijcai.org/proceedings/2025/175) <br> | IJCAI | 2025-08 | - |
| [**Dual-Domain Perspective on Degradation-Aware Fusion: A VLM-Guided Robust Infrared and Visible Image Fusion Framework**](https://doi.org/10.1016/j.infrared.2026.106561) <br> | Infrared Physics & Technology | 2025-09 | - |
| ![Star][s187] <br> [**RIS-FUSION: Rethinking Text-Driven Infrared and Visible Image Fusion from the Perspective of Referring Image Segmentation**](https://doi.org/10.1109/icassp55912.2026.11460485) <br> | ICASSP | 2025-09 | [Github](https://github.com/SijuMa2003/RIS-FUSION) |
| ![Star][s243] <br> [**A VLM guided network coupling degradation modeling for degradation aware infrared and visible image fusion**](https://www.nature.com/articles/s41598-026-38181-8) <br> | Scientific Reports | 2025-10 | [Github](https://github.com/Lmmh058/VGDCFusion) |
| ![Star][s94] <br> [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://doi.org/10.1609/aaai.v40i7.37451) <br> | AAAI | 2025-11 | [Github](https://github.com/Jiabo-Liu/CLIPPan) |
| ![Star][s219] <br> [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://doi.org/10.1609/aaai.v40i8.37548) <br> | AAAI | 2025-11 | [Github](https://github.com/doudou845133/MdaIF) |
| ![Star][s25] <br> [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) <br> | Scientific Reports | 2025-11 | [Github](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| ![Star][s194] <br> [**Text-Guided Channel Perturbation and Pre-Trained Knowledge Integration for Unified Multi-Modality Image Fusion**](https://doi.org/10.1609/aaai.v40i8.37581) <br> | AAAI | 2025-11 | [Github](https://github.com/ixilai/UP-Fusion) |
| ![Star][s195] <br> [**Text-Guided Semantic Alignment Network With Spatial-Frequency Interaction for Infrared-Visible Image Fusion Under Extreme Illumination**](https://doi.org/10.1109/tip.2025.3635048) <br> | TIP | 2025-11 | [Github](https://github.com/WentaoLi-CV/TSANet) |
| [**Multi-Grained Text-Guided Image Fusion for Multi-Exposure and Multi-Focus Scenarios**](https://openaccess.thecvf.com/content/WACV2026/html/Tang_Multi-Grained_Text-Guided_Image_Fusion_for_Multi-Exposure_and_Multi-Focus_Scenarios_WACV_2026_paper.html) <br> | WACV | 2025-12 | - |
| ![Star][s199] <br> [**Towards Unified Semantic and Controllable Image Fusion: A Diffusion Transformer Approach**](https://doi.org/10.1109/tpami.2025.3642842) <br> | TPAMI | 2025-12 | [Github](https://github.com/Henry-Lee-real/DiTFuse) |
| [**DLPFusion: Natural Language Prompted Infrared and Visible Image Fusion in Drone Scenarios**](https://doi.org/10.1007/s11036-026-02495-8) <br> | Mobile Networks and Applications | 2026-02 | - |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://doi.org/10.1609/aaai.v40i15.38261) <br> | AAAI | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| ![Star][s201] <br> [**Diff-MEF: Cross-Modal Diffusion Framework With Text Prompts and Semantic Perception for Multi-Exposure Image Fusion**](https://doi.org/10.1109/tip.2026.3674682) <br> | TIP | 2026-03 | [Github](https://github.com/hanna-xu/Diff-MEF) |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://doi.org/10.1016/j.sigpro.2026.110590) <br> | Signal Processing | 2026-03 | - |
| ![Star][s204] <br> [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) <br> | arXiv | 2026-04 | [Github](https://github.com/yc-cui/LLaRS) |
| [**EvaNet: Toward More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://doi.org/10.1109/tpami.2026.3681958) <br> | TPAMI | 2026-04 | [Project](https://github.com/AWCXV/EvaNet) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) <br> | arXiv | 2026-05 | - |
| ![Star][s238] <br> [**Degradation-Resistant Infrared-Visible Image Fusion With Auto-Generated Textual Objectives and Embedded Contrastive Learning**](https://doi.org/10.1109/tits.2026.3691773) <br> | T-ITS | 2026-05 | [Github](https://github.com/wyhlaowang/AutoFuse) |
| ![Star][s207] <br> [**Fusion in Your Way: Aligning Image Fusion with Heterogeneous Demands via Direct Preference Optimization**](https://openaccess.thecvf.com/content/CVPR2026/html/Su_Fusion_in_Your_Way_Aligning_Image_Fusion_with_Heterogeneous_Demands_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/suweijian1996/DPOFusion) |
| ![Star][s256] <br> [**Infrared and Visible Image Fusion With Language-Driven Loss and Knowledge Distillation**](https://doi.org/10.1109/tnnls.2026.3688448) <br> | TNNLS | 2026-05 | [Github](https://github.com/wyhlaowang/LDFusion) |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) <br> | arXiv | 2026-06 | - |
| ![Star][s210] <br> [**Text-Driven Fusion for Infrared and Visible Images: Achieving Image Scene Adaptation on Hyperbolic Space**](https://icml.cc/virtual/2026/poster/62712) <br> | ICML | 2026-06 | [Github](https://github.com/Shaoyun2023/TEDFusion) |
| ![Star][s233] <br> [**ConFusion: Continuous Fusion Space Learning for Fine-Grained Controllable Infrared and Visible Image Fusion**](https://doi.org/10.1145/3767308.3836300) <br> | ACM MM | 2026-07 | [Github](https://github.com/HeyufeiAnto/Confusion) |
| ![Star][s105] <br> [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://doi.org/10.1109/jiot.2026.3711070) <br> | IoT-J | 2026-07 | [Github](https://github.com/liujianpu/PTFuse) |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) <br> | arXiv | 2026-08 | - |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) <br> | NeurIPS | 2026-09 | - |
| [**EvoASF: Text guided evolutionary adaptive fusion for human preference aligned infrared visible image fusion**](https://doi.org/10.1016/j.knosys.2026.117087) <br> | Knowledge-Based Systems | 2026-09 | - |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://doi.org/10.55092/aias20260008) <br> | AIAS | 2026-09 | - |
| [**Beyond Resemblance: Image Fusion Reimagined**](https://arxiv.org/abs/2611.25453) <br> | arXiv | 2026-11 | - |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) <br> | arXiv | 2026-11 | - |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) <br> | arXiv | 2026-11 | - |
| [**ProtoFusion: Protocol-Guided Prompt Refinement for Generative Infrared and Visible Image Fusion**](https://arxiv.org/abs/2611.02877) <br> | arXiv | 2026-11 | [Project](https://erfect2020.github.io/ProtoFusion/) |
| [**Text-Guided Semantic Gating Network Incorporated with Degradation Mask for Infrared-Visible Image Fusion**](https://doi.org/10.1007/978-981-92-7192-4_4) <br> | ICIG | 2026-11 | - |
| ![Star][s240] <br> [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) <br> | NeurIPS | 2026-11 | [Github](https://github.com/ChenDoubleJ/V2VFusion) |
| [**FusionArbiter: Evidence-Constrained Agentic Reasoning for Reliable Remote Sensing Image Fusion**](https://arxiv.org/abs/2612.00848) <br> | arXiv | 2026-12 | - |

#### <a id="43-medical-imaging">4.3 Medical imaging</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge**](https://doi.org/10.1002/mp.12345) <br> | Medical Physics | 2017-10 | [Project](https://www.aapm.org/grandchallenge/lowdosect/) |
| ![Star][s284] <br> [**LoDoPaB-CT, a benchmark dataset for low-dose computed tomography reconstruction**](https://www.nature.com/articles/s41597-021-00893-z) <br> | Scientific Data | 2019-10 | [Github](https://github.com/jleuschn/lodopab_tech_ref) |
| ![Star][s274] <br> [**U2Fusion: A Unified Unsupervised Image Fusion Network**](https://hanna-xu.github.io/files/TPAMI_U2Fusion.pdf) <br> | TPAMI | 2020-07 | [Github](https://github.com/hanna-xu/U2Fusion) |
| [**Low-dose CT image and projection dataset**](https://doi.org/10.1002/mp.14594) <br> | Medical Physics | 2020-11 | [Project](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) |
| ![Star][s285] <br> [**PubMedCLIP: How Much Does CLIP Benefit Visual Question Answering in the Medical Domain?**](https://aclanthology.org/2023.findings-eacl.88/) <br> | EACL Findings | 2021-12 | [Github](https://github.com/sarahESL/PubMedCLIP) |
| ![Star][s286] <br> [**Making the Most of Text Semantics to Improve Biomedical Vision-Language Processing**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1557_ECCV_2022_paper.php) <br> | ECCV | 2022-04 | [Github](https://github.com/microsoft/hi-ml/tree/main/hi-ml-multimodal) |
| ![Star][s279] <br> [**CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) <br> | CVPR | 2022-11 | [Github](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) |
| ![Star][s280] <br> [**DDFM: Denoising Diffusion Model for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DDFM_Denoising_Diffusion_Model_for_Multi-Modality_Image_Fusion_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/Zhaozixiang1228/MMIF-DDFM) |
| ![Star][s47] <br> [**LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html) <br> | NeurIPS | 2023-06 | [Github](https://github.com/microsoft/LLaVA-Med) |
| ![Star][s282] <br> [**MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion**](https://hanna-xu.github.io/files/TPAMI_MURF.pdf) <br> | TPAMI | 2023-06 | [Github](https://github.com/hanna-xu/MURF) |
| [**Controllable Text-to-Image Synthesis for Multi-Modality MR Images**](https://openaccess.thecvf.com/content/WACV2024/html/Kim_Controllable_Text-to-Image_Synthesis_for_Multi-Modality_MR_Images_WACV_2024_paper.html) <br> | WACV | 2024-01 | - |
| ![Star][s151] <br> [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) <br> | ICML | 2024-02 | [Github](https://github.com/Zhaozixiang1228/IF-FILM) |
| ![Star][s111] <br> [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://doi.org/10.1109/bibm62325.2024.10822519) <br> | BIBM | 2024-03 | [Github](https://github.com/hao1635/LEDA) |
| ![Star][s112] <br> [**Transfer CLIP for Generalizable Image Denoising**](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Transfer_CLIP_for_Generalizable_Image_Denoising_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/alwaysuu/CLIPDenoising) |
| ![Star][s283] <br> [**Diff-IF: Multi-modality image fusion via diffusion model with fusion knowledge prior**](https://doi.org/10.1016/j.inffus.2024.102450) <br> | Information Fusion | 2024-05 | [Github](https://github.com/XunpengYi/Diff-IF) |
| [**Intelligent Agent Planning for Optimizing Parallel MRI Reconstruction via A Large Language Model**](https://doi.org/10.1109/embc53108.2024.10782629) <br> | EMBC | 2024-07 | - |
| ![Star][s287] <br> [**MiniGPT-Med: A Unified Vision-Language Model for Radiology Image Understanding**](https://openreview.net/forum?id=NenHFEg1Di) <br> | TMLR | 2024-07 | [Github](https://github.com/Vision-CAIR/MiniGPT-Med) |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://doi.org/10.1109/trpms.2025.3628646) <br> | TRPMS | 2024-08 | - |
| ![Star][s228] <br> [**Text-DiFuse: An interactive multi-modal image fusion framework based on text-modulated diffusion model**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45e409b46bebd648e9041a628a1a9964-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/Leiii-Cao/Text-DiFuse) |
| ![Star][s89] <br> [**HealthGPT: A Medical Large Vision-Language Model for Unifying Comprehension and Generation via Heterogeneous Knowledge Adaptation**](https://proceedings.mlr.press/v267/lin25n.html) <br> | ICML | 2025-02 | [Github](https://github.com/ZJU4HealthCare/HealthGPT) |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) <br> | arXiv | 2025-02 | - |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) <br> | arXiv | 2025-03 | - |
| ![Star][s175] <br> [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://doi.org/10.1007/s11263-025-02409-3) <br> | IJCV | 2025-03 | [Github](https://github.com/zhaolb4080/MTG-Fusion) |
| ![Star][s176] <br> [**Patient-Level Anatomy Meets Scanning-Level Physics: Personalized Federated Low-Dose CT Denoising Empowered by Large Language Model**](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Patient-Level_Anatomy_Meets_Scanning-Level_Physics_Personalized_Federated_Low-Dose_CT_Denoising_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/Zi-YuanYang/SCAN-PhysFed) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://doi.org/10.1109/icassp49660.2025.10889309) <br> | ICASSP | 2025-03 | - |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://doi.org/10.1109/tcsvt.2025.3545795) <br> | TCSVT | 2025-03 | - |
| [**AgentPolyp: Accurate Polyp Segmentation via Image Enhancement Agent**](https://doi.org/10.1109/lsp.2025.3591721) <br> | SPL | 2025-04 | - |
| [**CT-MIE: Computed Tomography Multi-Task Image Enhancement via Vision-Language Model**](https://doi.org/10.1109/icme59968.2025.11209378) <br> | ICME | 2025-06 | [Project](https://github.com/zyc-123/CT-MIE) |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://doi.org/10.1145/3731715.3733439) <br> | ICMR | 2025-06 | - |
| [**Taming Stable Diffusion for Computed Tomography Blind Super-Resolution**](https://doi.org/10.1007/978-3-032-07845-2_7) <br> | MICCAI WS | 2025-06 | - |
| ![Star][s237] <br> [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) <br> | NeurIPS | 2025-07 | [Github](https://github.com/taco-group/4KAgent) |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://doi.org/10.1007/s10278-025-01617-0) <br> | J. Imaging Inform. Med. | 2025-07 | - |
| ![Star][s217] <br> [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://doi.org/10.1109/trpms.2025.3638141) <br> | TRPMS | 2025-07 | [Github](https://github.com/hao1635/LangMamba) |
| [**SurgVisAgent: Multimodal Agentic Model for Versatile Surgical Visual Enhancement**](https://arxiv.org/abs/2507.02252) <br> | arXiv | 2025-07 | - |
| [**On the Utility of Foundation Models for Fast MRI: Vision-Language-Guided Image Reconstruction**](https://doi.org/10.1002/mrm.70374) <br> | Magn. Reson. Med. | 2025-11 | - |
| ![Star][s119] <br> [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) <br> | arXiv | 2025-11 | [Github](https://github.com/itu-biai/medsiglip-ldct-iqa) |
| [**Text Controllable PET Image Denoising**](https://doi.org/10.1117/12.3085804) <br> | SPIE | 2026-01 | - |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) <br> | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| ![Star][s44] <br> [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) <br> | CVPR | 2026-02 | [Github](https://github.com/FluoCLIP/FluoCLIP) |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | - |
| ![Star][s99] <br> [**Real-world unified denoising for multi-organ fast MRI: a large-scale prospective validation**](https://www.nature.com/articles/s41746-026-02548-y) <br> | npj Digital Medicine | 2026-03 | [Github](https://github.com/cgqzsyc/Real-world_MRI_Denoising) |
| [**Semantic Prior Embedding for Language-Guided Medical Image Reconstruction Quality Enhancement**](https://doi.org/10.1145/3809986.3810128) <br> | BIC | 2026-03 | - |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://doi.org/10.1016/j.sigpro.2026.110590) <br> | Signal Processing | 2026-03 | - |
| ![Star][s120] <br> [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) <br> | CVPRW | 2026-05 | [Github](https://github.com/yousranb/CT-DEGRADBENCH) |
| [**Leveraging Text-Modulated Semantic Guidance for Low-Light Endoscopic Image Enhancement**](https://doi.org/10.1109/tmi.2026.3694909) <br> | TMI | 2026-05 | - |
| ![Star][s245] <br> [**All-In-One medical image restoration via Text-Guided prompting and Dual-Domain modeling**](https://doi.org/10.1016/j.inffus.2026.104558) <br> | Information Fusion | 2026-06 | [Github](https://github.com/gluucose/UniMedIR) |
| [**LLM-Guided Secure Federated Visual Prompts with Deep Unfolding for MRI Reconstruction**](https://doi.org/10.1145/3805622.3810571) <br> | ICMR | 2026-06 | - |
| [**Voice-controlled super-resolution ultrasound imaging and reporting powered by multimodal large language models**](https://doi.org/10.1038/s41746-026-02924-8) <br> | npj Digital Medicine | 2026-06 | - |
| ![Star](https://img.shields.io/github/stars/akmaier/Agent4CT.svg?style=social&label=Star) <br> [**Agentic Autoresearch for CT Reconstruction**](https://arxiv.org/abs/2607.22824) <br> | arXiv | 2026-07 | [Github](https://github.com/akmaier/Agent4CT) |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) <br> | arXiv | 2026-08 | - |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) <br> | NeurIPS | 2026-09 | - |
| [**TAIR: Text-Guided Adaptive Prompt Refinement for Coarse-to-Fine all-in-One Medical Image Restoration**](https://doi.org/10.1007/978-3-032-38179-8_52) <br> | MICCAI | 2026-09 | - |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) <br> | ECCVW | 2026-10 | - |
| ![Star][s80] <br> [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) <br> | arXiv | 2026-10 | [Github](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) <br> | arXiv | 2026-11 | - |
| ![Star][s264] <br> [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/measure-before-you-repair) |
| ![Star][s107] <br> [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/agentic-ct-iqa) |
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) <br> | arXiv | 2026-12 | - |
| [**EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement**](https://arxiv.org/abs/2612.16763) <br> | arXiv | 2026-12 | - |

#### <a id="44-remote-sensing-video-and-3d-data">4.4 Remote sensing, video and 3D data</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s143] <br> [**Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions**](https://openaccess.thecvf.com/content/ICCV2023/html/Haque_Instruct-NeRF2NeRF_Editing_3D_Scenes_with_Instructions_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/ayaanzhaque/instruct-nerf2nerf) |
| ![Star][s225] <br> [**InNeRF360: Text-Guided 3D-Consistent Object Inpainting on 360-degree Neural Radiance Fields**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InNeRF360_Text-Guided_3D-Consistent_Object_Inpainting_on_360-degree_Neural_Radiance_Fields_CVPR_2024_paper.html) <br> | CVPR | 2023-05 | [Github](https://github.com/IVRL/InNeRF360) |
| [**ColorDiffuser: Video Colorization with Pretrained Text-to-Image Diffusion Models**](https://doi.org/10.1145/3746027.3755761) <br> | ACM MM | 2023-06 | [Project](https://colordiffuser.github.io/) |
| ![Star][s145] <br> [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://doi.org/10.1109/icra57147.2024.10611694) <br> | ICRA | 2023-07 | [Github](https://github.com/submagr/RIC) |
| ![Star][s255] <br> [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) <br> | arXiv | 2023-11 | [Github](https://github.com/allenai/satlas-super-resolution) |
| ![Star][s51] <br> [**Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels**](https://proceedings.mlr.press/v235/wu24ah.html) <br> | ICML | 2023-12 | [Github](https://github.com/Q-Future/Q-Align) |
| ![Star][s150] <br> [**Upscale-A-Video: Temporal-Consistent Diffusion Model for Real-World Video Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhou_Upscale-A-Video_Temporal-Consistent_Diffusion_Model_for_Real-World_Video_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/sczhou/Upscale-A-Video) |
| ![Star][s52] <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| ![Star][s153] <br> [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://doi.org/10.1609/aaai.v39i10.33203) <br> | AAAI | 2024-03 | [Github](https://github.com/zibojia/COCOCO) |
| ![Star][s154] <br> [**GaussCtrl: Multi-View Consistent Text-Driven 3D Gaussian Splatting Editing**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2153_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/ActiveVisionLab/gaussctrl) |
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) <br> | arXiv | 2024-06 | - |
| [**LaSe-E2V: Towards Language-guided Semantic-aware Event-to-Video Reconstruction**](https://neurips.cc/virtual/2024/poster/96723) <br> | NeurIPS | 2024-07 | [Project](https://vlislab22.github.io/LaSe-E2V/) |
| [**Triplane-Smoothed Video Dehazing with CLIP-Enhanced Generalization**](https://link.springer.com/article/10.1007/s11263-024-02161-0) <br> | IJCV | 2024-08 | - |
| [**L-C4: Language-based video colorization for creative and consistent color**](https://doi.org/10.1016/j.neucom.2025.132199) <br> | Neurocomputing | 2024-10 | - |
| ![Star][s54] <br> [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/SkyworkAI/Vitron) |
| ![Star][s7] <br> [**Enhancing Ultrahigh Resolution Remote Sensing Imagery Analysis With ImageRAG: A new framework**](https://doi.org/10.1109/mgrs.2025.3574742) <br> | GRSM | 2024-11 | [Github](https://github.com/om-ai-lab/ImageRAG) |
| ![Star][s87] <br> [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://doi.org/10.1109/tgrs.2026.3660506) <br> | TGRS | 2024-11 | [Github](https://github.com/chingheng0808/PromptHSI) |
| [**Leveraging Language-Aligned Visual Knowledge for Remote Sensing Image Spectral Super-Resolution**](https://doi.org/10.1109/whispers65427.2024.10876515) <br> | WHISPERS | 2024-12 | [Project](https://github.com/Mr-Bamboo/LAVER) |
| [**Universal Video Face Restoration Method Based on Vision-Language Model**](https://proceedings.mlr.press/v260/xu25a.html) <br> | ACML | 2024-12 | - |
| [**Semantic-Aware Guidance for Blind Super-Resolution of Remote Sensing Images**](https://doi.org/10.1109/lgrs.2025.3534824) <br> | GRSL | 2025-01 | - |
| ![Star][s38] <br> [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/ZhehuiWu/MP-HSIR) |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://doi.org/10.1109/tcsvt.2025.3545795) <br> | TCSVT | 2025-03 | - |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://doi.org/10.1109/tcsvt.2026.3657415) <br> | TCSVT | 2025-04 | - |
| [**TextSplat: Text-Guided Semantic Fusion for Generalizable Gaussian Splatting**](https://doi.org/10.1145/3746027.3755516) <br> | ACM MM | 2025-04 | - |
| ![Star][s91] <br> [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://doi.org/10.1109/tgrs.2025.3612420) <br> | TGRS | 2025-05 | [Github](https://github.com/Mr-Bamboo/SeG-SR) |
| ![Star][s127] <br> [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://doi.org/10.1609/aaai.v40i15.38285) <br> | AAAI | 2025-06 | [Github](https://github.com/xuanyuzhang21/VQ-Insight) |
| ![Star][s237] <br> [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) <br> | NeurIPS | 2025-07 | [Github](https://github.com/taco-group/4KAgent) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) <br> | WACV | 2025-07 | - |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) <br> | arXiv | 2025-08 | - |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) <br> | IJCAI | 2025-08 | - |
| ![Star][s41] <br> [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) <br> | ICML | 2025-08 | [Github](https://github.com/xiao-mi-d/Q-CLIP) |
| ![Star][s116] <br> [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://doi.org/10.1109/access.2025.3604810) <br> | IEEE Access | 2025-09 | [Github](https://github.com/mskimS2/GuideCAD) |
| ![Star][s190] <br> [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://doi.org/10.1016/j.patcog.2026.115113) <br> | PR | 2025-10 | [Github](https://github.com/yiiizuo/Edit-Your-Interest) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://doi.org/10.1109/jstsp.2025.3627128) <br> | JSTSP | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| ![Star][s94] <br> [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://doi.org/10.1609/aaai.v40i7.37451) <br> | AAAI | 2025-11 | [Github](https://github.com/Jiabo-Liu/CLIPPan) |
| [**Prompt-Based Consistent Video Colorization**](https://doi.org/10.1007/978-3-032-10185-3_43) <br> | ICIAP | 2025-11 | - |
| ![Star][s193] <br> [**SRSplat: Feed-Forward Super-Resolution Gaussian Splatting from Sparse Multi-View Images**](https://doi.org/10.1609/aaai.v40i6.42499) <br> | AAAI | 2025-11 | [Github](https://github.com/XinyuanHu66/SRSplat_Code) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) <br> | arXiv | 2025-11 | - |
| ![Star][s244] <br> [**Zero-Shot Video Deraining with Video Diffusion Models**](https://openaccess.thecvf.com/content/WACV2026/html/Varanka_Zero-Shot_Video_Deraining_with_Video_Diffusion_Models_WACV_2026_paper.html) <br> | WACV | 2025-11 | [Github](https://github.com/tvaranka/ZSVD) |
| ![Star][s288] <br> [**Lang3D-XL: Language Embedded 3D Gaussians for Large-scale Scenes**](https://doi.org/10.1145/3757377.3763973) <br> | SIGGRAPH Asia | 2025-12 | [Github](https://github.com/TAU-VAILab/Lang3D-XL) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://doi.org/10.1609/aaai.v40i8.37544) <br> | AAAI | 2025-12 | - |
| ![Star][s198] <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| [**QualiRAG: Retrieval-Augmented Generation for Visual Quality Understanding**](https://arxiv.org/abs/2601.18195) <br> | arXiv | 2026-01 | [Project](https://github.com/clh124/QualiRAG) |
| ![Star][s43] <br> [**S3-CLIP: Video Super Resolution for Person-ReID**](https://doi.org/10.1109/wacvw68408.2026.00174) <br> | WACVW | 2026-01 | [Github](https://github.com/TomasDelaney/S3-CLIP) |
| [**SCENE: Semantic-aware Codec Enhancement with Neural Embeddings**](https://doi.org/10.1109/ICASSP55912.2026.11460563) <br> | ICASSP | 2026-01 | - |
| [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://doi.org/10.1145/3767308.3838677) <br> | ACM MM | 2026-01 | [Project](https://github.com/michaelliyunhao/VideoAesBench) |
| [**DLPFusion: Natural Language Prompted Infrared and Visible Image Fusion in Drone Scenarios**](https://doi.org/10.1007/s11036-026-02495-8) <br> | Mobile Networks and Applications | 2026-02 | - |
| [**Tiled Prompts: Overcoming Prompt Misguidance in Image and Video Super-Resolution**](https://eccv.ecva.net/virtual/2026/poster/4355) <br> | ECCV | 2026-02 | [Project](https://bryanswkim.github.io/tiled-prompts/) |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://doi.org/10.1609/aaai.v40i15.38261) <br> | AAAI | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| ![Star][s101] <br> [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/shreshthsaini/Beyond8Bits) |
| ![Star][s204] <br> [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) <br> | arXiv | 2026-04 | [Github](https://github.com/yc-cui/LLaRS) |
| ![Star][s205] <br> [**GenSmoke-GS: A Multi-Stage Method for Novel View Synthesis from Smoke-Degraded Images Using a Generative Model**](https://arxiv.org/abs/2604.03039) <br> | arXiv | 2026-04 | [Github](https://github.com/plbbl/GenSmoke-GS) |
| ![Star][s69] <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| ![Star][s289] <br> [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) <br> | NeurIPS | 2026-05 | [Github](https://github.com/Zhong-Chenchen/SenseBench) |
| ![Star][s103] <br> [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://doi.org/10.1109/qomex69967.2026.11618383) <br> | QoMEX | 2026-06 | [Github](https://github.com/swarna96/DAL-PCQA) |
| ![Star][s222] <br> [**Inverting the Streaming-Diffusion Bottleneck: Video-Rate MLLM-Conditioned Edit Diffusion on a Consumer GPU**](https://arxiv.org/abs/2606.05981) <br> | arXiv | 2026-06 | [Github](https://github.com/otanl/dreamlite-stream) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | - |
| ![Star][s209] <br> [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://doi.org/10.5244/c.40.175) <br> | BMVC | 2026-06 | [Github](https://github.com/batuhanntosun/RG-FVR) |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) <br> | arXiv | 2026-06 | - |
| [**CompressedVQA-AEV: Full-Reference and No-Reference Quality Assessment Models for Asymmetric Encoded Videos**](https://arxiv.org/abs/2607.04606) <br> | arXiv | 2026-07 | [Project](https://github.com/sunwei925/CompressedVQA-AEV) |
| ![Star][s17] <br> [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://doi.org/10.1016/j.isprsjprs.2026.07.028) <br> | ISPRS JPRS | 2026-07 | [Github](https://github.com/zzaiyan/CoRE-UIR) |
| ![Star][s247] <br> [**DiffCVE: Diffusion-based Compressed Video Enhancement**](https://arxiv.org/abs/2607.07195) <br> | arXiv | 2026-07 | [Github](https://github.com/wqmaker/DiffCVE) |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) <br> | arXiv | 2026-07 | - |
| ![Star][s104] <br> [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) <br> | arXiv | 2026-07 | [Github](https://github.com/sunwei925/DroneIQA-VLE) |
| ![Star][s263] <br> [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) <br> | arXiv | 2026-07 | [Github](https://github.com/drdecurto/LLMforge) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://doi.org/10.1109/tcsvt.2026.3716410) <br> | TCSVT | 2026-07 | - |
| ![Star][s77] <br> [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) <br> | ASME IDETC/CIE | 2026-07 | [Github](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**SpatialQ: Understanding 3D Gaussian Splatting Scene Quality via Visual-based MLLM**](https://arxiv.org/abs/2607.26595) <br> | arXiv | 2026-07 | - |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) <br> | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| ![Star][s265] <br> [**AgenticCADedit: A Stateful, Tool-Mediated Agentic Approach to Multimodal 3D CAD Editing**](https://arxiv.org/abs/2609.29621) <br> | arXiv | 2026-08 | [Github](https://github.com/agenticCADedit/agenticCADedit) |
| ![Star][s137] <br> [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) <br> | AAAI | 2026-08 | [Github](https://github.com/jyfu-vcl/CodecArena_public) |
| [**Hand-drawn sketch to parametric 3D CAD using a multimodal LLM and an intermediate representation**](https://link.springer.com/article/10.1007/s00170-026-19035-z) <br> | IJAMT | 2026-08 | - |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://doi.org/10.1145/3767308.3836503) <br> | ACM MM | 2026-08 | - |
| ![Star][s18] <br> [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) <br> | arXiv | 2026-08 | [Github](https://github.com/jzhws/LLaVA-Assessor) |
| ![Star][s123] <br> [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) <br> | arXiv | 2026-08 | [Github](https://github.com/Cad-Kernel/MIRAGE-CAD) |
| ![Star][s211] <br> [**OmniVR: Audio-Video Conditional Generation for Archival Footage Restoration**](https://arxiv.org/abs/2608.04224) <br> | arXiv | 2026-08 | [Github](https://github.com/xin1u/OminiVR) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) <br> | arXiv | 2026-08 | - |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) <br> | arXiv | 2026-08 | - |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) <br> | arXiv | 2026-09 | - |
| [**Agentic Multimodal Models for Environmental Hyperspectral Unmixing**](https://arxiv.org/abs/2609.01289) <br> | arXiv | 2026-09 | - |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) <br> | arXiv | 2026-10 | - |
| ![Star][s124] <br> [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) <br> | arXiv | 2026-10 | [Github](https://github.com/lolo123-123/VGCap) |
| ![Star][s266] <br> [**CADFather: Autonomous CAD Reconstruction through Coordinated Tool Use**](https://arxiv.org/abs/2610.09127) <br> | arXiv | 2026-10 | [Github](https://github.com/kulibinai/cadfather) |
| [**Composable CAD: Sketch-to-CAD Program Synthesis in Parts**](https://arxiv.org/abs/2611.01165) <br> | arXiv | 2026-10 | - |
| ![Star][s78] <br> [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) <br> | arXiv | 2026-10 | [Github](https://github.com/heli-qi/EORestore-Agent) |
| [**Explicit Regional Representations For Video Quality Assessment**](https://arxiv.org/abs/2610.36978) <br> | arXiv | 2026-10 | - |
| [**From Static Models to Editable CAD: A Design-Intent-Aware Framework for Reverse Parametrization**](https://arxiv.org/abs/2611.00777) <br> | arXiv | 2026-10 | - |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) <br> | arXiv | 2026-10 | - |
| ![Star][s79] <br> [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://doi.org/10.1145/3767308.3835531) <br> | ACM MM | 2026-10 | [Github](https://github.com/ggaojian/PrimitiveCAD) |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) <br> | arXiv | 2026-11 | - |
| ![Star][s267] <br> [**Beyond Appearance: Evidence-Guided Programmatic 3D Scene Reconstruction with Agentic Lighting Reasoning**](https://arxiv.org/abs/2611.24565) <br> | arXiv | 2026-11 | [Github](https://github.com/lyf1212/LightHarness_Code) |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) <br> | arXiv | 2026-11 | - |
| ![Star][s268] <br> [**CoAgent3D: Relation-Guided Cooperative Repair for Agentic 3D Scene Reconstruction**](https://arxiv.org/abs/2611.41251) <br> | arXiv | 2026-11 | [Github](https://github.com/NJU3DV-HumanoidGroup/CoAgent3D) |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) <br> | arXiv | 2026-11 | - |
| ![Star][s264] <br> [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/measure-before-you-repair) |
| ![Star][s240] <br> [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) <br> | NeurIPS | 2026-11 | [Github](https://github.com/ChenDoubleJ/V2VFusion) |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) <br> | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**Zero-Shot Benchmarking of Unified Multimodal Models for Shallow-Water UAV Image Distortion Assessment and Restoration**](https://arxiv.org/abs/2611.09740) <br> | arXiv | 2026-11 | - |
| [**AgentReconArena: Benchmarking VLM Agents on 3D Reconstruction**](https://arxiv.org/abs/2612.15179) <br> | arXiv | 2026-12 | [Project](https://agentreconarena.github.io/) |
| [**ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation**](https://arxiv.org/abs/2612.18421) <br> | arXiv | 2026-12 | - |
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) <br> | arXiv | 2026-12 | - |
| [**Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering**](https://arxiv.org/abs/2612.14084) <br> | arXiv | 2026-12 | [Project](https://xupaya.github.io/dragent/) |
| [**FusionArbiter: Evidence-Constrained Agentic Reasoning for Reliable Remote Sensing Image Fusion**](https://arxiv.org/abs/2612.00848) <br> | arXiv | 2026-12 | - |
| ![Star][s269] <br> [**Mathes: Multi-Agent Tool Harness Framework with Evolving Strategies for Agentic Single-view 3D Reconstruction**](https://arxiv.org/abs/2612.10899) <br> | arXiv | 2026-12 | [Github](https://github.com/adamcwan/mathes) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) <br> | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| ![Star][s248] <br> [**SHARP: A Self-Improving Hyperspectral Agent for Restoration and Planning**](https://arxiv.org/abs/2612.07138) <br> | arXiv | 2026-12 | [Github](https://github.com/ZhehuiWu/SHARP) |
| [**VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification**](https://arxiv.org/abs/2612.02631) <br> | arXiv | 2026-12 | - |

---

## <a id="datasets">Datasets</a>

| Task | Dataset | Size | Repo / Download | Description |
|---|---|---:|---|---|
| SR | [DIV2K](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Agustsson_NTIRE_2017_Challenge_CVPR_2017_paper.html) | 800 / 100 / 100 | [Download](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | Images in the train, validation and test sets, respectively. |
| SR | [RealSR](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) | 459 / 100 | [Repo](https://github.com/csjcai/RealSR) | RealSR v3 scenes captured at multiple focal lengths. |
| SR | [DRealSR](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/471_ECCV_2020_paper.php) | 2,507 pairs | [Repo](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution) | Pairs at ×2, ×3 and ×4 in the original paper, including test splits. |
| LLIE | [LOLv1](https://daooshee.github.io/BMVC2018website/chen_bmvc18.pdf) | 485 / 15 | [Download](https://daooshee.github.io/BMVC2018website/) | Real paired low-light and normal-light images for training and testing. |
| LLIE | [MIT-Adobe FiveK](https://doi.org/10.1109/CVPR.2011.5995413) | 5,000 originals | [Download](https://data.csail.mit.edu/graphics/fivek/) | Five expert retouches per photograph, for 25,000 edited outputs. |
| LLIE | [LOLv2](https://doi.org/10.1109/tip.2021.3050850) | 689 / 100 real, 900 / 100 synthetic | [Repo](https://github.com/flyywh/SGM-Low-Light) | Training and test pairs by subset. |
| Dehaze | [RESIDE](https://doi.org/10.1109/TIP.2018.2867951) | 13,990 ITS, 1,000 SOTS | [Repo](https://github.com/Boyiliee/RESIDE-dataset-link) | Selected subsets only. ITS is indoor training data. SOTS contains indoor and outdoor tests. |
| Dehaze | [NH-Haze](https://openaccess.thecvf.com/content_CVPRW_2020/html/w31/Ancuti_NH-HAZE_An_Image_Dehazing_Benchmark_With_Non-Homogeneous_Hazy_and_Haze-Free_CVPRW_2020_paper.html) | 55 scenes | [Download](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) | Paired outdoor scenes with non-homogeneous haze. |
| Dehaze | [Haze-4K](https://doi.org/10.1145/3474085.3475331) | 3,000 / 1,000 | [Repo](https://github.com/liuye123321/DMT-Net) | Synthetic hazy and clear image pairs with physical annotations. |
| Inpainting | [CelebA](https://openaccess.thecvf.com/content_iccv_2015/html/Liu_Deep_Learning_Face_ICCV_2015_paper.html) | 202,599 images | [Download](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | Face attributes and aligned face images. |
| Inpainting | [CelebA-HQ](https://iclr.cc/virtual/2018/poster/204) | 30,000 images | [Author scripts](https://github.com/tkarras/progressive_growing_of_gans) | High-resolution subset derived from CelebA. The author repository provides preparation scripts. |
| Inpainting, Derain | [MSCOCO](https://doi.org/10.1007/978-3-319-10602-1_48) | ≈328k images | [Download](https://cocodataset.org/#download) | Approximate image count in the original COCO paper. Counts vary by release. |
| Derain | [Rain100H](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html) | 1,800 / 100 original | [Third-party index](https://github.com/MingTian99/Deraining_Studies/blob/master/DerainDatasets.md) | The later split has 200 test pairs. The linked third-party index distinguishes both versions. |
| Derain | [RainDrop](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html) | 861 training pairs | [Repo](https://github.com/rui1996/DeRaindrop) | Real images with adherent droplets. Report the test subset separately when evaluating. |
| Deblur | [GoPro](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html) | 2,103 / 1,111 | [Download](https://seungjunnah.github.io/Datasets/gopro) | GOPRO Large training and test pairs synthesized from high-frame-rate video. |
| Deblur | [RealBlur](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/4924_ECCV_2020_paper.php) | 3,758 / 980 | [Repo](https://github.com/rimchang/RealBlur) | RealBlur training and test pairs captured with different exposure times. |
| Deblur | [HIDE](https://openaccess.thecvf.com/content_ICCV_2019/html/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.html) | 6,397 / 2,025 | [Repo](https://github.com/joanshen0508/HA_deblur) | Human-centered real-world motion blur pairs. |
| CT denoising | [LDCT-and-Projection-Data (TCIA)](https://doi.org/10.1002/mp.14594) | 299 clinical exams | [Collection](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | Clinical CT images and projection data across head, chest and abdomen. TCIA lists phantom data separately. |
| CT denoising | [2016 AAPM Low Dose CT Grand Challenge](https://doi.org/10.1002/mp.12345) | 10 / 20 cases | [Challenge](https://www.aapm.org/grandchallenge/lowdosect/) | 2016 challenge training and test cases. Slice counts depend on preprocessing. |
| CT denoising | [Mayo-2020 preprocessed](https://doi.org/10.1002/mp.14594) | Derivative | [Third-party mirror](https://www.kaggle.com/datasets/tridibjyotidas/mayo-2020-preprocessed/data) | Third-party preprocessed release. The paper describes the parent collection. Check split provenance before use. |

### <a id="datasets-and-data-collection">Datasets and data collection</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**A Database of Human Segmented Natural Images and its Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics**](https://vision.ics.uci.edu/papers/a-database-of-human-segmented-natural-images-and-2001/) <br> | ICCV | 2001-07 | [Project](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) |
| [**A Statistical Evaluation of Recent Full Reference Image Quality Assessment Algorithms**](https://utw10503.utweb.utexas.edu/publications/2006/hrs-transIP-06.pdf) <br> | TIP | 2006-10 | [Project](https://live.ece.utexas.edu/research/quality/subjective.htm) |
| [**Learning Photographic Global Tonal Adjustment with a Database of Input/Output Image Pairs**](https://doi.org/10.1109/CVPR.2011.5995413) <br> | CVPR | 2011-06 | [Project](https://data.csail.mit.edu/graphics/fivek/) |
| [**Im2Text: Describing Images Using 1 Million Captioned Photographs**](https://proceedings.neurips.cc/paper_files/paper/2011/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html) <br> | NeurIPS | 2011-12 | [Project](https://www.cs.rice.edu/~vo9/sbucaptions/) |
| ![Star](https://img.shields.io/github/stars/cocodataset/cocoapi.svg?style=social&label=Star) <br> [**Microsoft COCO: Common Objects in Context**](https://doi.org/10.1007/978-3-319-10602-1_48) <br> | ECCV | 2014-05 | [Github](https://github.com/cocodataset/cocoapi) |
| [**Deep Learning Face Attributes in the Wild**](https://openaccess.thecvf.com/content_iccv_2015/html/Liu_Deep_Learning_Face_ICCV_2015_paper.html) <br> | ICCV | 2014-11 | [Project](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| ![Star](https://img.shields.io/github/stars/tylin/coco-caption.svg?style=social&label=Star) <br> [**Microsoft COCO Captions: Data Collection and Evaluation Server**](https://arxiv.org/abs/1504.00325) <br> | arXiv | 2015-04 | [Github](https://github.com/tylin/coco-caption) |
| ![Star][s290] <br> [**Single Image Super-Resolution From Transformed Self-Exemplars**](https://openaccess.thecvf.com/content_cvpr_2015/html/Huang_Single_Image_Super-Resolution_2015_CVPR_paper.html) <br> | CVPR | 2015-06 | [Github](https://github.com/jbhuang0604/SelfExSR) |
| ![Star][s291] <br> [**A Holistic Approach to Cross-Channel Image Noise Modeling and Its Application to Image Denoising**](https://openaccess.thecvf.com/content_cvpr_2016/html/Nam_A_Holistic_Approach_CVPR_2016_paper.html) <br> | CVPR | 2016-06 | [Github](https://github.com/woozzu/ccnoise) |
| ![Star][s292] <br> [**Deep Joint Rain Detection and Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html) <br> | CVPR | 2016-09 | [Github](https://github.com/ZhangXinNan/RainDetectionAndRemoval) |
| ![Star][s293] <br> [**Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring**](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html) <br> | CVPR | 2016-12 | [Github](https://github.com/SeungjunNah/DeepDeblur_release) |
| [**LIME: Low-Light Image Enhancement via Illumination Map Estimation**](https://doi.org/10.1109/TIP.2016.2639450) <br> | TIP | 2016-12 | [Project](https://sites.google.com/view/xjguo/lime) |
| ![Star][s294] <br> [**Image De-Raining Using a Conditional Generative Adversarial Network**](https://doi.org/10.1109/tcsvt.2019.2920407) <br> | TCSVT | 2017-01 | [Github](https://github.com/hezhangsprinter/ID-CGAN) |
| [**Benchmarking Denoising Algorithms With Real Photographs**](https://openaccess.thecvf.com/content_cvpr_2017/html/Plotz_Benchmarking_Denoising_Algorithms_CVPR_2017_paper.html) <br> | CVPR | 2017-07 | [Project](https://noise.visinf.tu-darmstadt.de/) |
| [**NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study**](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Agustsson_NTIRE_2017_Challenge_CVPR_2017_paper.html) <br> | CVPRW | 2017-07 | [Project](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| [**DesnowNet: Context-Aware Deep Network for Snow Removal**](https://doi.org/10.1109/TIP.2018.2806202) <br> | TIP | 2017-08 | [Project](https://sites.google.com/view/yunfuliu/desnownet) |
| [**Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge**](https://doi.org/10.1002/mp.12345) <br> | Medical Physics | 2017-10 | [Project](https://www.aapm.org/grandchallenge/lowdosect/) |
| ![Star][s295] <br> [**Progressive Growing of GANs for Improved Quality, Stability, and Variation**](https://iclr.cc/virtual/2018/poster/204) <br> | ICLR | 2017-10 | [Github](https://github.com/tkarras/progressive_growing_of_gans) |
| ![Star][s296] <br> [**Attentive Generative Adversarial Network for Raindrop Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html) <br> | CVPR | 2017-11 | [Github](https://github.com/rui1996/DeRaindrop) |
| ![Star](https://img.shields.io/github/stars/Boyiliee/RESIDE-dataset-link.svg?style=social&label=Star) <br> [**Benchmarking Single-Image Dehazing and Beyond**](https://doi.org/10.1109/TIP.2018.2867951) <br> | TIP | 2017-12 | [Github](https://github.com/Boyiliee/RESIDE-dataset-link) |
| ![Star][s297] <br> [**The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**](https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html) <br> | CVPR | 2018-01 | [Github](https://github.com/richzhang/PerceptualSimilarity) |
| ![Star][s298] <br> [**Real-world Noisy Image Denoising: A New Benchmark**](https://arxiv.org/abs/1804.02603) <br> | arXiv | 2018-04 | [Github](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset) |
| ![Star](https://img.shields.io/github/stars/AbdoKamel/sidd-ground-truth-image-estimation.svg?style=social&label=Star) <br> [**A High-Quality Denoising Dataset for Smartphone Cameras**](https://openaccess.thecvf.com/content_cvpr_2018/html/Abdelhamed_A_High-Quality_Denoising_CVPR_2018_paper.html) <br> | CVPR | 2018-06 | [Github](https://github.com/AbdoKamel/sidd-ground-truth-image-estimation) |
| ![Star](https://img.shields.io/github/stars/google-research-datasets/conceptual-captions.svg?style=social&label=Star) <br> [**Conceptual Captions: A Cleaned, Hypernymed, Image Alt-text Dataset For Automatic Image Captioning**](https://aclanthology.org/P18-1238/) <br> | ACL | 2018-07 | [Github](https://github.com/google-research-datasets/conceptual-captions) |
| ![Star][s299] <br> [**Deep Retinex Decomposition for Low-Light Enhancement**](https://daooshee.github.io/BMVC2018website/chen_bmvc18.pdf) <br> | BMVC | 2018-08 | [Github](https://github.com/weichen582/RetinexNet) |
| ![Star][s300] <br> [**Heavy Rain Image Restoration: Integrating Physics Model and Conditional Adversarial Learning**](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Heavy_Rain_Image_Restoration_Integrating_Physics_Model_and_Conditional_Adversarial_CVPR_2019_paper.html) <br> | CVPR | 2019-04 | [Github](https://github.com/liruoteng/HeavyRainRemoval) |
| ![Star][s301] <br> [**Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model**](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) <br> | ICCV | 2019-04 | [Github](https://github.com/csjcai/RealSR) |
| ![Star][s302] <br> [**Human-Aware Motion Deblurring**](https://openaccess.thecvf.com/content_ICCV_2019/html/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.html) <br> | ICCV | 2019-10 | [Github](https://github.com/joanshen0508/HA_deblur) |
| ![Star][s284] <br> [**LoDoPaB-CT, a benchmark dataset for low-dose computed tomography reconstruction**](https://www.nature.com/articles/s41597-021-00893-z) <br> | Scientific Data | 2019-10 | [Github](https://github.com/jleuschn/lodopab_tech_ref) |
| ![Star][s273] <br> [**Real-MFF: A large realistic multi-focus image dataset with ground truth**](https://discovery.ucl.ac.uk/id/eprint/10106972/7/Xue_1-s2.0-S0167865520303007-main.pdf) <br> | PRL | 2020-03 | [Github](https://github.com/Zancelot/Real-MFF) |
| [**NH-HAZE: An Image Dehazing Benchmark with Non-Homogeneous Hazy and Haze-Free Images**](https://openaccess.thecvf.com/content_CVPRW_2020/html/w31/Ancuti_NH-HAZE_An_Image_Dehazing_Benchmark_With_Non-Homogeneous_Hazy_and_Haze-Free_CVPRW_2020_paper.html) <br> | CVPRW | 2020-05 | [Project](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) |
| ![Star][s303] <br> [**Component Divide-and-Conquer for Real-World Image Super-Resolution**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/471_ECCV_2020_paper.php) <br> | ECCV | 2020-08 | [Github](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution) |
| ![Star][s304] <br> [**Real-World Blur Dataset for Learning and Benchmarking Deblurring Algorithms**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/4924_ECCV_2020_paper.php) <br> | ECCV | 2020-08 | [Github](https://github.com/rimchang/RealBlur) |
| [**Low-dose CT image and projection dataset**](https://doi.org/10.1002/mp.14594) <br> | Medical Physics | 2020-11 | [Project](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) |
| ![Star][s305] <br> [**Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement**](https://doi.org/10.1109/tip.2021.3050850) <br> | TIP | 2021-01 | [Github](https://github.com/flyywh/SGM-Low-Light) |
| ![Star](https://img.shields.io/github/stars/google-research-datasets/conceptual-12m.svg?style=social&label=Star) <br> [**Conceptual 12M: Pushing Web-Scale Image-Text Pre-Training To Recognize Long-Tail Visual Concepts**](https://openaccess.thecvf.com/content/CVPR2021/html/Changpinyo_Conceptual_12M_Pushing_Web-Scale_Image-Text_Pre-Training_To_Recognize_Long-Tail_Visual_CVPR_2021_paper.html) <br> | CVPR | 2021-02 | [Github](https://github.com/google-research-datasets/conceptual-12m) |
| ![Star][s306] <br> [**From Synthetic to Real: Image Dehazing Collaborating with Unlabeled Real Data**](https://doi.org/10.1145/3474085.3475331) <br> | ACM MM | 2021-08 | [Github](https://github.com/liuye123321/DMT-Net) |
| ![Star][s275] <br> [**PIAFusion: A progressive infrared and visible image fusion network based on illumination aware**](https://doi.org/10.1016/j.inffus.2022.03.007) <br> | Information Fusion | 2022-03 | [Github](https://github.com/Linfeng-Tang/PIAFusion) |
| ![Star][s276] <br> [**Target-Aware Dual Adversarial Learning and a Multi-Scenario Multi-Modality Benchmark To Fuse Infrared and Visible for Object Detection**](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) <br> | CVPR | 2022-03 | [Github](https://github.com/JinyuanLiu-CV/TarDAL) |
| ![Star][s307] <br> [**Not Just Streaks: Towards Ground Truth for Single Image Deraining**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1506_ECCV_2022_paper.php) <br> | ECCV | 2022-06 | [Github](https://github.com/UCLA-VMG/GT-RAIN) |
| ![Star](https://img.shields.io/github/stars/CelebV-HQ/CelebV-HQ.svg?style=social&label=Star) <br> [**CelebV-HQ: A Large-Scale Video Facial Attributes Dataset**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/709_ECCV_2022_paper.php) <br> | ECCV | 2022-07 | [Github](https://github.com/CelebV-HQ/CelebV-HQ) |
| [**LAION-5B: An open large-scale dataset for training next generation image-text models**](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a1859debfb3b59d094f3504d5ebb6c25-Abstract-Datasets_and_Benchmarks.html) <br> | NeurIPS | 2022-10 | [Project](https://laion.ai/blog/laion-5b/) |
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) <br> | EMNLP | 2023-03 | - |
| ![Star][s308] <br> [**Segment Anything**](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html) <br> | ICCV | 2023-04 | [Github](https://github.com/facebookresearch/segment-anything) |
| ![Star](https://img.shields.io/github/stars/OSU-NLP-Group/MagicBrush.svg?style=social&label=Star) <br> [**MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image Editing**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/64008fa30cba9b4d1ab1bd3bd3d57d61-Abstract-Datasets_and_Benchmarks.html) <br> | NeurIPS | 2023-06 | [Github](https://github.com/OSU-NLP-Group/MagicBrush) |
| ![Star][s255] <br> [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) <br> | arXiv | 2023-11 | [Github](https://github.com/allenai/satlas-super-resolution) |
| ![Star][s5] <br> [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s309] <br> [**EmbodiedScan: A Holistic Multi-Modal 3D Perception Suite Towards Embodied AI**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_EmbodiedScan_A_Holistic_Multi-Modal_3D_Perception_Suite_Towards_Embodied_AI_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/Sage-PhysicalAI/EmbodiedScan) |
| ![Star][s148] <br> [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](https://openreview.net/forum?id=qBTgnk2HAf) <br> | TMLR | 2023-12 | [Github](https://github.com/xvjiarui/IMProv) |
| ![Star][s52] <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| ![Star][s159] <br> [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) <br> | CVPR | 2024-04 | [Github](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| ![Star][s5] <br> [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://doi.org/10.1109/tip.2025.3639998) <br> | TIP | 2024-05 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star][s310] <br> [**Towards Injecting Medical Visual Knowledge into Multimodal LLMs at Scale**](https://aclanthology.org/2024.emnlp-main.418/) <br> | EMNLP | 2024-06 | [Github](https://github.com/FreedomIntelligence/HuatuoGPT-Vision) |
| ![Star][s236] <br> [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://doi.org/10.1145/3696409.3700178) <br> | MMAsia | 2024-10 | [Github](https://github.com/wangzrk/LMHaze) |
| [**Range-Null Latent Prior-guided Consistency Model for Low Light Image Enhancement**](https://openreview.net/forum?id=Y8i3rF4Umc) <br> | OpenReview | 2024-10 | - |
| ![Star][s166] <br> [**AnyEdit: Mastering Unified High-Quality Image Editing for Any Idea**](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_AnyEdit_Mastering_Unified_High-Quality_Image_Editing_for_Any_Idea_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/ZJU4EmbodiedAI/AnyEdit) |
| ![Star][s311] <br> [**StoryTeller: Improving Long Video Description through Global Audio-Visual Character Identification**](https://arxiv.org/abs/2411.07076) <br> | arXiv | 2024-11 | [Github](https://github.com/hyc2026/StoryTeller) |
| ![Star][s312] <br> [**GIE-Bench: Towards Grounded Evaluation for Text-Guided Image Editing**](https://arxiv.org/abs/2505.11493) <br> | arXiv | 2025-05 | [Github](https://github.com/apple-aiml-research/ml-gie-bench) |
| ![Star][s115] <br> [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) <br> | NeurIPS | 2025-05 | [Github](https://github.com/PKU-YuanGroup/ImgEdit) |
| ![Star][s126] <br> [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) <br> | CVPR | 2025-06 | [Github](https://github.com/alexlai2860/SnowMaster) |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://doi.org/10.1007/s44267-025-00083-0) <br> | VisIntell | 2025-07 | [Project](https://github.com/wangzrk/DehazeMamba) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) <br> | WACV | 2025-07 | - |
| ![Star][s24] <br> [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://doi.org/10.1609/aaai.v40i11.37846) <br> | AAAI | 2025-08 | [Github](https://github.com/sxfly99/FGResQ) |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) <br> | arXiv | 2025-09 | - |
| ![Star][s250] <br> [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TIGER-AI-Lab/EditReward) |
| ![Star][s116] <br> [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://doi.org/10.1109/access.2025.3604810) <br> | IEEE Access | 2025-09 | [Github](https://github.com/mskimS2/GuideCAD) |
| ![Star][s258] <br> [**Pico-Banana-400K: A Large-Scale Dataset for Text-Guided Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Qian_Pico-Banana-400K_A_Large-Scale_Dataset_for_Text-Guided_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2025-10 | [Github](https://github.com/apple-aiml-research/pico-banana-400k) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) <br> | ECCV | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| [**DiffSeg30k: A Multi-Turn Diffusion Editing Benchmark for Localized AIGC Detection**](https://arxiv.org/abs/2511.19111) <br> | arXiv | 2025-11 | [HuggingFace](https://huggingface.co/datasets/Chaos2629/Diffseg30k) |
| ![Star][s65] <br> [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://doi.org/10.1609/aaai.v40i6.42464) <br> | AAAI | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| ![Star][s198] <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| [**Q-Bench-Portrait: Benchmarking Multimodal Large Language Models on Portrait Image Quality Perception**](https://arxiv.org/abs/2601.18346) <br> | arXiv | 2026-01 | - |
| ![Star][s132] <br> [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) <br> | arXiv | 2026-01 | [Github](https://github.com/aba122/Q-Hawkeye) |
| [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://doi.org/10.1145/3767308.3838677) <br> | ACM MM | 2026-01 | [Project](https://github.com/michaelliyunhao/VideoAesBench) |
| ![Star][s44] <br> [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) <br> | CVPR | 2026-02 | [Github](https://github.com/FluoCLIP/FluoCLIP) |
| ![Star][s313] <br> [**How Well Do Models Follow Visual Instructions? VIBE: A Systematic Benchmark for Visual Instruction-Driven Image Editing**](https://arxiv.org/abs/2602.01851) <br> | arXiv | 2026-02 | [Github](https://github.com/hwanyu112/VIBE-Benchmark) |
| ![Star][s251] <br> [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) <br> | arXiv | 2026-02 | [Github](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) <br> | arXiv | 2026-02 | - |
| ![Star][s252] <br> [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/ChonghuinanWang/CREval) |
| ![Star][s98] <br> [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) <br> | ECCV | 2026-03 | [Github](https://github.com/IntMeGroup/EditHF) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://doi.org/10.1016/j.displa.2026.103494) <br> | Displays | 2026-03 | - |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | - |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Project](https://github.com/lizhuangzi/R4-CGQA) |
| ![Star][s101] <br> [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/shreshthsaini/Beyond8Bits) |
| [**DistortBench: Benchmarking Vision Language Models on Image Distortion Identification**](https://arxiv.org/abs/2604.19966) <br> | ICML WS (EMM-QA) | 2026-04 | - |
| ![Star][s314] <br> [**NTIRE 2026 The 3rd Restore Any Image Model (RAIM) Challenge: Professional Image Quality Assessment (Track 1)**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Qin_NTIRE_2026_The_3rd_Restore_Any_Image_Model_RAIM_Challenge_CVPRW_2026_paper.html) <br> | CVPRW | 2026-04 | [Github](https://github.com/narthchin/RAIM-PIQA) |
| ![Star][s69] <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| ![Star][s120] <br> [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) <br> | CVPRW | 2026-05 | [Github](https://github.com/yousranb/CT-DEGRADBENCH) |
| ![Star][s71] <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| ![Star][s102] <br> [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) <br> | arXiv | 2026-05 | [Github](https://github.com/GeorgeMLP/sketch_edit) |
| ![Star][s289] <br> [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) <br> | NeurIPS | 2026-05 | [Github](https://github.com/Zhong-Chenchen/SenseBench) |
| ![Star][s103] <br> [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://doi.org/10.1109/qomex69967.2026.11618383) <br> | QoMEX | 2026-06 | [Github](https://github.com/swarna96/DAL-PCQA) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) <br> | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| ![Star][s75] <br> [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) <br> | NeurIPS | 2026-06 | [Github](https://github.com/nianbai006/SDG) |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) <br> | arXiv | 2026-07 | - |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://doi.org/10.1109/tcsvt.2026.3716410) <br> | TCSVT | 2026-07 | - |
| ![Star][s77] <br> [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) <br> | ASME IDETC/CIE | 2026-07 | [Github](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) <br> | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| ![Star][s137] <br> [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) <br> | AAAI | 2026-08 | [Github](https://github.com/jyfu-vcl/CodecArena_public) |
| ![Star][s18] <br> [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) <br> | arXiv | 2026-08 | [Github](https://github.com/jzhws/LLaVA-Assessor) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) <br> | arXiv | 2026-08 | - |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) <br> | arXiv | 2026-09 | - |
| [**An Evolutionary Agentic Approach for Open-ended Image Quality Perception**](https://arxiv.org/abs/2609.22942) <br> | arXiv | 2026-09 | [Project](https://github.com/2kxx/PACE) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) <br> | arXiv | 2026-09 | - |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | - |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) <br> | arXiv | 2026-10 | - |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) <br> | arXiv | 2026-10 | - |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) <br> | arXiv | 2026-11 | - |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) <br> | arXiv | 2026-11 | - |
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) <br> | arXiv | 2026-12 | - |

### <a id="benchmarks-and-evaluation-protocols">Benchmarks and evaluation protocols</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Benchmarking Denoising Algorithms With Real Photographs**](https://openaccess.thecvf.com/content_cvpr_2017/html/Plotz_Benchmarking_Denoising_Algorithms_CVPR_2017_paper.html) <br> | CVPR | 2017-07 | [Project](https://noise.visinf.tu-darmstadt.de/) |
| [**Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge**](https://doi.org/10.1002/mp.12345) <br> | Medical Physics | 2017-10 | [Project](https://www.aapm.org/grandchallenge/lowdosect/) |
| ![Star][s298] <br> [**Real-world Noisy Image Denoising: A New Benchmark**](https://arxiv.org/abs/1804.02603) <br> | arXiv | 2018-04 | [Github](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset) |
| ![Star][s304] <br> [**Real-World Blur Dataset for Learning and Benchmarking Deblurring Algorithms**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/4924_ECCV_2020_paper.php) <br> | ECCV | 2020-08 | [Github](https://github.com/rimchang/RealBlur) |
| ![Star][s48] <br> [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) <br> | CVPR | 2023-08 | [Github](https://github.com/JIA-Lab-research/LISA) |
| ![Star][s309] <br> [**EmbodiedScan: A Holistic Multi-Modal 3D Perception Suite Towards Embodied AI**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_EmbodiedScan_A_Holistic_Multi-Modal_3D_Perception_Suite_Towards_Embodied_AI_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/Sage-PhysicalAI/EmbodiedScan) |
| ![Star](https://img.shields.io/github/stars/anguyen8/vision-llms-are-blind.svg?style=social&label=Star) <br> [**Vision Language Models Are Blind: Failing to Translate Detailed Visual Features into Words**](https://www.nature.com/articles/s44488-026-00020-0) <br> | Communications AI & Computing | 2024-07 | [Github](https://github.com/anguyen8/vision-llms-are-blind) |
| ![Star][s170] <br> [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://doi.org/10.1609/aaai.v39i6.32651) <br> | AAAI | 2024-11 | [Github](https://github.com/speedster01mct/Image-Regeneration) |
| ![Star][s312] <br> [**GIE-Bench: Towards Grounded Evaluation for Text-Guided Image Editing**](https://arxiv.org/abs/2505.11493) <br> | arXiv | 2025-05 | [Github](https://github.com/apple-aiml-research/ml-gie-bench) |
| ![Star][s115] <br> [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) <br> | NeurIPS | 2025-05 | [Github](https://github.com/PKU-YuanGroup/ImgEdit) |
| ![Star][s61] <br> [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-05 | [Github](https://github.com/aimagelab/DICE) |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) <br> | arXiv | 2025-08 | - |
| ![Star][s11] <br> [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TianyuCodings/EdiVal) |
| [**Evaluating Robustness of Vision-Language Models Under Noisy Conditions**](https://doi.org/10.1109/ccwc67433.2026.11393772) <br> | CCWC | 2025-09 | - |
| ![Star](https://img.shields.io/github/stars/prazmara/defog-detection-benchmark.svg?style=social&label=Star) <br> [**From Filters to VLMs: Benchmarking Defogging Methods through Object Detection and Segmentation Performance**](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/html/Aryashad_From_Filters_to_VLMs_Benchmarking_Defogging_Methods_through_Object_Detection_WACVW_2026_paper.html) <br> | WACVW | 2025-10 | [Github](https://github.com/prazmara/defog-detection-benchmark) |
| ![Star][s262] <br> [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) <br> | arXiv | 2025-10 | [Github](https://github.com/HerzogFL/VisPainter) |
| [**DiffSeg30k: A Multi-Turn Diffusion Editing Benchmark for Localized AIGC Detection**](https://arxiv.org/abs/2511.19111) <br> | arXiv | 2025-11 | [HuggingFace](https://huggingface.co/datasets/Chaos2629/Diffseg30k) |
| ![Star][s198] <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| [**Q-Bench-Portrait: Benchmarking Multimodal Large Language Models on Portrait Image Quality Perception**](https://arxiv.org/abs/2601.18346) <br> | arXiv | 2026-01 | - |
| [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://doi.org/10.1145/3767308.3838677) <br> | ACM MM | 2026-01 | [Project](https://github.com/michaelliyunhao/VideoAesBench) |
| ![Star][s313] <br> [**How Well Do Models Follow Visual Instructions? VIBE: A Systematic Benchmark for Visual Instruction-Driven Image Editing**](https://arxiv.org/abs/2602.01851) <br> | arXiv | 2026-02 | [Github](https://github.com/hwanyu112/VIBE-Benchmark) |
| ![Star][s251] <br> [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) <br> | arXiv | 2026-02 | [Github](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge) |
| [**MCIE: Multimodal LLM-Driven Complex Instruction Image Editing with Spatial Guidance**](https://doi.org/10.1609/aaai.v40i4.37225) <br> | AAAI | 2026-02 | - |
| ![Star][s252] <br> [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/ChonghuinanWang/CREval) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://doi.org/10.1016/j.displa.2026.103494) <br> | Displays | 2026-03 | - |
| [**Image Quality Assessment of Vision-language Models using Psychophysical Data**](https://arxiv.org/abs/2603.24578) <br> | CIC | 2026-03 | - |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | - |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Project](https://github.com/lizhuangzi/R4-CGQA) |
| [**DistortBench: Benchmarking Vision Language Models on Image Distortion Identification**](https://arxiv.org/abs/2604.19966) <br> | ICML WS (EMM-QA) | 2026-04 | - |
| [**EvaNet: Toward More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://doi.org/10.1109/tpami.2026.3681958) <br> | TPAMI | 2026-04 | [Project](https://github.com/AWCXV/EvaNet) |
| ![Star][s314] <br> [**NTIRE 2026 The 3rd Restore Any Image Model (RAIM) Challenge: Professional Image Quality Assessment (Track 1)**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Qin_NTIRE_2026_The_3rd_Restore_Any_Image_Model_RAIM_Challenge_CVPRW_2026_paper.html) <br> | CVPRW | 2026-04 | [Github](https://github.com/narthchin/RAIM-PIQA) |
| ![Star][s69] <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| ![Star][s120] <br> [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) <br> | CVPRW | 2026-05 | [Github](https://github.com/yousranb/CT-DEGRADBENCH) |
| ![Star][s253] <br> [**Employing Vision-Language Models for Face Image Quality Assessment**](https://doi.org/10.1109/fg67764.2026.11557013) <br> | FG | 2026-05 | [Github](https://github.com/ThEnded32/VLM4FIQA) |
| ![Star][s289] <br> [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) <br> | NeurIPS | 2026-05 | [Github](https://github.com/Zhong-Chenchen/SenseBench) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | - |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) <br> | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) <br> | arXiv | 2026-06 | - |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) <br> | arXiv | 2026-06 | - |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) <br> | arXiv | 2026-06 | - |
| ![Star][s263] <br> [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) <br> | arXiv | 2026-07 | [Github](https://github.com/drdecurto/LLMforge) |
| ![Star][s137] <br> [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) <br> | AAAI | 2026-08 | [Github](https://github.com/jyfu-vcl/CodecArena_public) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) <br> | arXiv | 2026-09 | - |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://doi.org/10.1145/3767308.3835726) <br> | ACM MM | 2026-09 | - |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) <br> | arXiv | 2026-10 | - |
| ![Star][s260] <br> [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) <br> | arXiv | 2026-10 | [Github](https://github.com/vivo/BluePixel) |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | - |
| [**Geometric Similarity in VLM Low-Level Vision Representations**](https://arxiv.org/abs/2610.00848) <br> | arXiv | 2026-10 | - |
| ![Star][s254] <br> [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) <br> | arXiv | 2026-10 | [Github](https://github.com/dhryougit/Hallucination-Assessment) |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) <br> | arXiv | 2026-11 | - |

### <a id="evaluation-metrics-and-perception">Evaluation metrics and perception</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Image Quality Assessment: From Error Visibility to Structural Similarity**](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) <br> | TIP | 2004-04 | [Project](https://ece.uwaterloo.ca/~z70wang/research/ssim/) |
| [**A Statistical Evaluation of Recent Full Reference Image Quality Assessment Algorithms**](https://utw10503.utweb.utexas.edu/publications/2006/hrs-transIP-06.pdf) <br> | TIP | 2006-10 | [Project](https://live.ece.utexas.edu/research/quality/subjective.htm) |
| [**Making a “Completely Blind” Image Quality Analyzer**](https://doi.org/10.1109/LSP.2012.2227726) <br> | SPL | 2012-11 | [Project](https://live.ece.utexas.edu/research/quality/niqe_release.zip) |
| ![Star][s315] <br> [**GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium**](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html) <br> | NeurIPS | 2017-06 | [Github](https://github.com/bioinf-jku/TTUR) |
| [**The Perception-Distortion Tradeoff**](https://openaccess.thecvf.com/content_cvpr_2018/html/Blau_The_Perception-Distortion_Tradeoff_CVPR_2018_paper.html) <br> | CVPR | 2017-11 | [Project](https://webee.technion.ac.il/people/tomermic/PerceptionDistortion/PD_tradeoff.htm) |
| ![Star][s297] <br> [**The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**](https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html) <br> | CVPR | 2018-01 | [Github](https://github.com/richzhang/PerceptualSimilarity) |
| ![Star](https://img.shields.io/github/stars/mchong6/FID_IS_infinity.svg?style=social&label=Star) <br> [**Effectively Unbiased FID and Inception Score and Where to Find Them**](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.html) <br> | CVPR | 2019-11 | [Github](https://github.com/mchong6/FID_IS_infinity) |
| ![Star][s83] <br> [**MUSIQ: Multi-Scale Image Quality Transformer**](https://openaccess.thecvf.com/content/ICCV2021/html/Ke_MUSIQ_Multi-Scale_Image_Quality_Transformer_ICCV_2021_paper.html) <br> | ICCV | 2021-08 | [Github](https://github.com/google-research/google-research/tree/master/musiq) |
| ![Star](https://img.shields.io/github/stars/IIGROUP/MANIQA.svg?style=social&label=Star) <br> [**MANIQA: Multi-Dimension Attention Network for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/html/Yang_MANIQA_Multi-Dimension_Attention_Network_for_No-Reference_Image_Quality_Assessment_CVPRW_2022_paper.html) <br> | CVPRW | 2022-04 | [Github](https://github.com/IIGROUP/MANIQA) |
| ![Star][s255] <br> [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) <br> | arXiv | 2023-11 | [Github](https://github.com/allenai/satlas-super-resolution) |
| ![Star][s316] <br> [**Rethinking Cross-Domain Evaluation for Face Forgery Detection with Semantic Fine-grained Alignment and Mixture-of-Experts**](https://arxiv.org/abs/2604.21478) <br> | arXiv | 2026-04 | [Github](https://github.com/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | - |

---

## <a id="related-surveys-recommended">Related Surveys Recommended</a>

|  Title  |   Venue  |   Date   |   Code   |  Note  |
|:--------|:--------:|:--------:|:--------:|:-------|
| [**Brief review of image denoising techniques**](https://doi.org/10.1186/s42492-019-0016-7) <br> | Vis. Comput. Ind. Biomed. Art | 2019-07 | - | Spatial, transform-domain, variational, and deep learning methods for image denoising. |
| [**Deep Audio-visual Learning: A Survey**](https://doi.org/10.1007/s11633-021-1293-0) <br> | IJAC | 2020-01 | - | Deep learning methods for combining audio and visual information. |
| ![Star](https://img.shields.io/github/stars/pzhren/Awesome-NAS.svg?style=social&label=Star) <br> [**A Comprehensive Survey of Neural Architecture Search: Challenges and Solutions**](https://www.xiaojun.ai/papers/NAS-Survey.pdf) <br> | ACM CSUR | 2020-06 | [Repo](https://github.com/pzhren/Awesome-NAS) | Search spaces, search strategies, and performance evaluation in neural architecture search. |
| [**A Survey of Embodied AI: From Simulators to Research Tasks**](https://doi.org/10.1109/TETCI.2022.3141105) <br> | TETCI | 2021-03 | - | Embodied agents, simulation environments, and interactive tasks. |
| ![Star](https://img.shields.io/github/stars/Xiaofeng-life/AwesomeDehazing.svg?style=social&label=Star) <br> [**A Comprehensive Survey and Taxonomy on Single Image Dehazing Based on Deep Learning**](https://doi.org/10.1145/3576918) <br> | ACM CSUR | 2021-06 | [Repo](https://github.com/Xiaofeng-life/AwesomeDehazing) | Deep learning methods and benchmarks for single-image dehazing. |
| [**Low-Light Image Enhancement: A Comparative Review and Prospects**](https://doi.org/10.1109/ACCESS.2022.3197629) <br> | IEEE Access | 2022-08 | - | A comparison of low-light enhancement methods, from histogram equalization to deep learning. |
| ![Star](https://img.shields.io/github/stars/jingyi0000/VLM_survey.svg?style=social&label=Star) <br> [**Vision-Language Models for Vision Tasks: A Survey**](https://doi.org/10.1109/tpami.2024.3369699) <br> | TPAMI | 2023-04 | [Repo](https://github.com/jingyi0000/VLM_survey) | VLM methodology for vision tasks, including pretraining, transfer learning, distillation, datasets, and benchmarks. |
| ![Star](https://img.shields.io/github/stars/MiG-NJU/Awesome-Multimodal-Large-Language-Models.svg?style=social&label=Star) <br> [**A Survey on Multimodal Large Language Models**](https://doi.org/10.1093/nsr/nwae403) <br> | NSR | 2023-06 | [Repo](https://github.com/MiG-NJU/Awesome-Multimodal-Large-Language-Models) | Core MLLM architectures, training data, instruction tuning, evaluation, and common issues such as hallucination. |
| [**Data efficient deep learning for medical image analysis: A survey**](https://arxiv.org/abs/2310.06557) <br> | arXiv | 2023-10 | - | Supervision and data efficiency in deep learning for medical image analysis. |
| [**Exploring the Frontier of Vision-Language Models: A Survey of Current Methodologies and Future Directions**](https://arxiv.org/abs/2404.07214) <br> | arXiv | 2024-02 | - | Broad overview of VLM model families, training paradigms, and benchmarks, with an emphasis on capabilities and limitations. |
| ![Star](https://img.shields.io/github/stars/ChunmingHe/awesome-diffusion-models-in-low-level-vision.svg?style=social&label=Star) <br> [**Diffusion Models in Low-Level Vision: A Survey**](https://doi.org/10.1109/tpami.2025.3545047) <br> | TPAMI | 2024-06 | [Repo](https://github.com/ChunmingHe/awesome-diffusion-models-in-low-level-vision) | Diffusion-based methods for low-level vision, including task formulations, architectures, and training design patterns. |
| ![Star](https://img.shields.io/github/stars/Harbinzzy/All-in-One-Image-Restoration-Survey.svg?style=social&label=Star) <br> [**A Survey on All-in-One Image Restoration: Taxonomy, Evaluation and Future Trends**](https://doi.org/10.1109/tpami.2025.3598132) <br> | TPAMI | 2024-10 | [Repo](https://github.com/Harbinzzy/All-in-One-Image-Restoration-Survey) | All-in-one image restoration models covering multi-task, multi-degradation, unified training, and evaluation protocols. |
| ![Star](https://img.shields.io/github/stars/tamlhp/awesome-instructional-editing.svg?style=social&label=Star) <br> [**Instruction-Guided Editing Controls for Images and Multimedia: A Survey in LLM era**](https://arxiv.org/abs/2411.09955) <br> | arXiv | 2024-11 | [Repo](https://github.com/tamlhp/awesome-instructional-editing) | Instruction-driven image and multimedia editing, covering control types, model families, and evaluation for edit fidelity and consistency. |
| ![Star](https://img.shields.io/github/stars/zli12321/Vision-Language-Models-Overview.svg?style=social&label=Star) <br> [**A Survey of State of the Art Large Vision Language Models: Alignment, Benchmark, Evaluations and Challenges**](https://doi.org/10.1109/cvprw67362.2025.00147) <br> | CVPRW | 2025-01 | [Repo](https://github.com/zli12321/Vision-Language-Models-Overview) | LVLM design and evaluation, focusing on alignment, benchmark suites, failure modes, and measurement practices. |
| ![Star](https://img.shields.io/github/stars/SufyanDanish/VLM-Survey-.svg?style=social&label=Star) <br> [**A comprehensive survey of Vision–Language Models: Pretrained models, fine-tuning, prompt engineering, adapters, and benchmark datasets**](https://doi.org/10.1016/j.inffus.2025.103623) <br> | Information Fusion | 2025-08 | [Repo](https://github.com/SufyanDanish/VLM-Survey-) | Pretrained VLMs, fine-tuning, prompt engineering, adapters, and benchmark datasets. |
| ![Star](https://img.shields.io/github/stars/ChaudharyUPES/A-comprehensive-review-on-Multi-weather-restoration.svg?style=social&label=Star) <br> [**Clear Roads, Clear Vision: Advancements in Multi-Weather Restoration for Smart Transportation**](https://doi.org/10.1109/tits.2026.3681601) <br> | TITS | 2025-10 | [Repo](https://github.com/ChaudharyUPES/A-comprehensive-review-on-Multi-weather-restoration) | Multi-weather restoration for intelligent transportation systems. |
| [**Vision Language Models: A Survey of 26K Papers**](https://arxiv.org/abs/2510.09586) <br> | arXiv | 2025-10 | - | Trend analysis and taxonomy at scale, summarizing research directions from a large paper collection. |
| [**10 Open Challenges Steering the Future of Vision-Language-Action Models**](https://doi.org/10.1609/aaai.v40i46.41333) <br> | AAAI | 2025-11 | - | Ten open challenges for vision-language-action models. |
| [**Vision Encoders in Vision-Language Models: A Survey**](https://jina.ai/pdf/vision-encoder-survey.pdf) <br> | Tech Report | 2025-12 | - | Vision encoder design choices for VLMs, including architecture families, scaling trends, and practical tradeoffs. |
| ![Star](https://img.shields.io/github/stars/MingyuLiu1/Language-Driven-IR-and-IQA.svg?style=social&label=Star) <br> [**Language-Driven Image Restoration and Semantic-Aware Quality Assessment: A Survey**](https://www.preprints.org/manuscript/202603.2366/v2) <br> | Preprints.org | 2026-03 | [Repo](https://github.com/MingyuLiu1/Language-Driven-IR-and-IQA) | A survey of language-guided restoration and semantic-aware image quality assessment. |
| [**The New Frontier of Quality Evaluation for Visual Sensors: A Survey of Large Multimodal Model-Based Methods**](https://www.mdpi.com/1424-8220/26/8/2530) <br> | Sensors | 2026-04 | - | A survey of large multimodal models for evaluating image and video quality. |
| [**Medical Vision-Language Models: Existing Technologies, Clinical Applications and Future Directions**](https://www.mdpi.com/1424-8220/26/13/3998) <br> | Sensors | 2026-06 | - | Medical vision–language models, including model design and clinical applications. |
| [**Vision–Language Models in Ultrasound Imaging: A Comprehensive Review**](https://www.mdpi.com/2313-433x/12/10/493) <br> | Journal of Imaging | 2026-10 | - | Ultrasound vision-language models, including scan-quality and standard-plane tasks. |
| [**Semantic and Multimodal Approaches to Content Restoration: An Image-Centered Review**](https://www.mdpi.com/1424-8220/26/22/7344) <br> | Sensors | 2026-11 | - | An image-centered review of semantic and multimodal methods for content restoration. |

---

## <a id="others">Other Awesome VLM Papers</a>

### <a id="foundations-and-general-purpose-models">Foundations and general-purpose models</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star][s315] <br> [**GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium**](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html) <br> | NeurIPS | 2017-06 | [Github](https://github.com/bioinf-jku/TTUR) |
| ![Star][s295] <br> [**Progressive Growing of GANs for Improved Quality, Stability, and Variation**](https://iclr.cc/virtual/2018/poster/204) <br> | ICLR | 2017-10 | [Github](https://github.com/tkarras/progressive_growing_of_gans) |
| ![Star][s81] <br> [**Parameter-Efficient Transfer Learning for NLP**](https://proceedings.mlr.press/v97/houlsby19a.html) <br> | ICML | 2019-02 | [Github](https://github.com/google-research/adapter-bert) |
| ![Star](https://img.shields.io/github/stars/openai/lm-human-preferences.svg?style=social&label=Star) <br> [**Fine-Tuning Language Models from Human Preferences**](https://arxiv.org/abs/1909.08593) <br> | arXiv | 2019-09 | [Github](https://github.com/openai/lm-human-preferences) |
| ![Star][s270] <br> [**Taming Transformers for High-Resolution Image Synthesis**](https://openaccess.thecvf.com/content/CVPR2021/html/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.html) <br> | CVPR | 2020-12 | [Github](https://github.com/CompVis/taming-transformers) |
| ![Star](https://img.shields.io/github/stars/openai/CLIP.svg?style=social&label=Star) <br> [**Learning Transferable Visual Models From Natural Language Supervision**](https://proceedings.mlr.press/v139/radford21a.html) <br> | ICML | 2021-01 | [Github](https://github.com/openai/CLIP) |
| [**Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision**](https://proceedings.mlr.press/v139/jia21b.html) <br> | ICML | 2021-02 | [Project](https://research.google/blog/align-scaling-up-visual-and-vision-language-representation-learning-with-noisy-text-supervision/) |
| ![Star][s82] <br> [**LoRA: Low-Rank Adaptation of Large Language Models**](https://iclr.cc/virtual/2022/poster/6319) <br> | ICLR | 2021-06 | [Github](https://github.com/microsoft/LoRA) |
| [**Florence: A New Foundation Model for Computer Vision**](https://arxiv.org/abs/2111.11432) <br> | arXiv | 2021-11 | [Project](https://www.microsoft.com/en-us/research/blog/azure-ai-milestone-new-foundation-model-florence-v1-0-pushing-vision-and-vision-language-state-of-the-art/) |
| ![Star](https://img.shields.io/github/stars/facebookresearch/mae.svg?style=social&label=Star) <br> [**Masked Autoencoders Are Scalable Vision Learners**](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html) <br> | CVPR | 2021-11 | [Github](https://github.com/facebookresearch/mae) |
| ![Star][s285] <br> [**PubMedCLIP: How Much Does CLIP Benefit Visual Question Answering in the Medical Domain?**](https://aclanthology.org/2023.findings-eacl.88/) <br> | EACL Findings | 2021-12 | [Github](https://github.com/sarahESL/PubMedCLIP) |
| ![Star](https://img.shields.io/github/stars/salesforce/BLIP.svg?style=social&label=Star) <br> [**BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation**](https://proceedings.mlr.press/v162/li22n.html) <br> | ICML | 2022-01 | [Github](https://github.com/salesforce/BLIP) |
| ![Star](https://img.shields.io/github/stars/DianCh/AdaContrast.svg?style=social&label=Star) <br> [**Contrastive Test-Time Adaptation**](https://openaccess.thecvf.com/content/CVPR2022/html/Chen_Contrastive_Test-Time_Adaptation_CVPR_2022_paper.html) <br> | CVPR | 2022-04 | [Github](https://github.com/DianCh/AdaContrast) |
| [**Flamingo: a Visual Language Model for Few-Shot Learning**](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html) <br> | NeurIPS | 2022-04 | [Project](https://deepmind.google/blog/tackling-multiple-tasks-with-a-single-visual-language-model/) |
| ![Star][s286] <br> [**Making the Most of Text Semantics to Improve Biomedical Vision-Language Processing**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1557_ECCV_2022_paper.php) <br> | ECCV | 2022-04 | [Github](https://github.com/microsoft/hi-ml/tree/main/hi-ml-multimodal) |
| ![Star](https://img.shields.io/github/stars/quangvnai/grit.svg?style=social&label=Star) <br> [**GRIT: Faster and Better Image Captioning Transformer Using Dual Visual Features**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/2605_ECCV_2022_paper.php) <br> | ECCV | 2022-07 | [Github](https://github.com/quangvnai/grit) |
| [**PaLI: A Jointly-Scaled Multilingual Language-Image Model**](https://iclr.cc/virtual/2023/poster/11441) <br> | ICLR | 2022-09 | [Project](https://sites.research.google/pali/) |
| [**Introducing ChatGPT**](https://openai.com/index/chatgpt/) <br> | OpenAI | 2022-11 | - |
| ![Star][s46] <br> [**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**](https://proceedings.mlr.press/v202/li23q.html) <br> | ICML | 2023-01 | [Github](https://github.com/salesforce/LAVIS/tree/main/projects/blip2) |
| ![Star](https://img.shields.io/github/stars/lllyasviel/ControlNet.svg?style=social&label=Star) <br> [**Adding Conditional Control to Text-to-Image Diffusion Models**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html) <br> | ICCV | 2023-02 | [Github](https://github.com/lllyasviel/ControlNet) |
| ![Star](https://img.shields.io/github/stars/microsoft/BiomedCLIP_data_pipeline.svg?style=social&label=Star) <br> [**A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image–Text Pairs**](https://doi.org/10.1056/aioa2400640) <br> | NEJM AI | 2023-03 | [Github](https://github.com/microsoft/BiomedCLIP_data_pipeline) |
| [**GPT-4 Technical Report**](https://cdn.openai.com/papers/gpt-4.pdf) <br> | OpenAI | 2023-03 | - |
| ![Star](https://img.shields.io/github/stars/google-research/big_vision.svg?style=social&label=Star) <br> [**Sigmoid Loss for Language Image Pre-Training**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/google-research/big_vision) |
| ![Star](https://img.shields.io/github/stars/facebookresearch/dinov2.svg?style=social&label=Star) <br> [**DINOv2: Learning Robust Visual Features without Supervision**](https://openreview.net/forum?id=a68SUt6zFt) <br> | TMLR | 2023-04 | [Github](https://github.com/facebookresearch/dinov2) |
| ![Star](https://img.shields.io/github/stars/Vision-CAIR/MiniGPT-4.svg?style=social&label=Star) <br> [**MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/50623630a2372839c078474efa6c0cb8-Abstract-Conference.html) <br> | ICLR | 2023-04 | [Github](https://github.com/Vision-CAIR/MiniGPT-4) |
| ![Star][s308] <br> [**Segment Anything**](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html) <br> | ICCV | 2023-04 | [Github](https://github.com/facebookresearch/segment-anything) |
| ![Star][s3] <br> [**Visual Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html) <br> | NeurIPS | 2023-04 | [Github](https://github.com/haotian-liu/LLaVA) |
| ![Star](https://img.shields.io/github/stars/eric-mitchell/direct-preference-optimization.svg?style=social&label=Star) <br> [**Direct Preference Optimization: Your Language Model is Secretly a Reward Model**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) <br> | NeurIPS | 2023-05 | [Github](https://github.com/eric-mitchell/direct-preference-optimization) |
| ![Star][s46] <br> [**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a6a435e75419a836fe47ab6793623e6-Abstract-Conference.html) <br> | NeurIPS | 2023-05 | [Github](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) |
| ![Star](https://img.shields.io/github/stars/microsoft/unilm.svg?style=social&label=Star) <br> [**Grounding Multimodal Large Language Models to the World**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/e112a4671e8779aa9f640a0e3f81bd26-Abstract-Conference.html) <br> | ICLR | 2023-06 | [Github](https://github.com/microsoft/unilm/tree/master/kosmos-2) |
| ![Star][s47] <br> [**LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html) <br> | NeurIPS | 2023-06 | [Github](https://github.com/microsoft/LLaVA-Med) |
| ![Star][s48] <br> [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) <br> | CVPR | 2023-08 | [Github](https://github.com/JIA-Lab-research/LISA) |
| ![Star][s3] <br> [**Improved Baselines with Visual Instruction Tuning**](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html) <br> | CVPR | 2023-10 | [Github](https://github.com/haotian-liu/LLaVA) |
| ![Star](https://img.shields.io/github/stars/mistralai/mistral-inference.svg?style=social&label=Star) <br> [**Mistral 7B**](https://arxiv.org/abs/2310.06825) <br> | arXiv | 2023-10 | [Github](https://github.com/mistralai/mistral-inference) |
| ![Star](https://img.shields.io/github/stars/PKU-YuanGroup/Chat-UniVi.svg?style=social&label=Star) <br> [**Chat-UniVi: Unified Visual Representation Empowers Large Language Models with Image and Video Understanding**](https://openaccess.thecvf.com/content/CVPR2024/html/Jin_Chat-UniVi_Unified_Visual_Representation_Empowers_Large_Language_Models_with_Image_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/PKU-YuanGroup/Chat-UniVi) |
| ![Star](https://img.shields.io/github/stars/zai-org/CogVLM.svg?style=social&label=Star) <br> [**CogVLM: Visual Expert for Pretrained Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dc06d4d2792265fb5454a6092bfd5c6a-Abstract-Conference.html) <br> | NeurIPS | 2023-11 | [Github](https://github.com/zai-org/CogVLM) |
| [**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**](https://openaccess.thecvf.com/content/CVPR2024/html/Xiao_Florence-2_Advancing_a_Unified_Representation_for_a_Variety_of_Vision_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [HuggingFace](https://huggingface.co/microsoft/Florence-2-large) |
| ![Star](https://img.shields.io/github/stars/X-PLUG/mPLUG-Owl.svg?style=social&label=Star) <br> [**mPLUG-Owl2: Revolutionizing Multi-modal Large Language Model with Modality Collaboration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ye_mPLUG-Owl2_Revolutionizing_Multi-modal_Large_Language_Model_with_Modality_Collaboration_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/X-PLUG/mPLUG-Owl) |
| [**Gemini: A Family of Highly Capable Multimodal Models**](https://arxiv.org/abs/2312.11805) <br> | arXiv | 2023-12 | [Project](https://blog.google/technology/ai/google-gemini-ai/) |
| ![Star][s3] <br> [**LLaVA-NeXT: Improved reasoning, OCR, and world knowledge**](https://llava-vl.github.io/blog/2024-01-30-llava-next/) <br> | Blog | 2024-01 | [Github](https://github.com/haotian-liu/LLaVA) |
| ![Star](https://img.shields.io/github/stars/ByungKwanLee/CoLLaVO.svg?style=social&label=Star) <br> [**CoLLaVO: Crayon Large Language and Vision mOdel**](https://doi.org/10.18653/v1/2024.findings-acl.66) <br> | ACL Findings | 2024-02 | [Github](https://github.com/ByungKwanLee/CoLLaVO) |
| ![Star](https://img.shields.io/github/stars/deepseek-ai/DeepSeek-Math.svg?style=social&label=Star) <br> [**DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**](https://arxiv.org/abs/2402.03300) <br> | arXiv | 2024-02 | [Github](https://github.com/deepseek-ai/DeepSeek-Math) |
| ![Star](https://img.shields.io/github/stars/microsoft/MMCTAgent.svg?style=social&label=Star) <br> [**MMCTAgent: Multi-modal Critical Thinking Agent Framework for Complex Visual Reasoning**](https://www.microsoft.com/en-us/research/publication/mmctagent-multi-modal-critical-thinking-agent-framework-for-complex-visual-reasoning/) <br> | NeurIPSW | 2024-05 | [Github](https://github.com/microsoft/MMCTAgent) |
| ![Star][s310] <br> [**Towards Injecting Medical Visual Knowledge into Multimodal LLMs at Scale**](https://aclanthology.org/2024.emnlp-main.418/) <br> | EMNLP | 2024-06 | [Github](https://github.com/FreedomIntelligence/HuatuoGPT-Vision) |
| ![Star][s287] <br> [**MiniGPT-Med: A Unified Vision-Language Model for Radiology Image Understanding**](https://openreview.net/forum?id=NenHFEg1Di) <br> | TMLR | 2024-07 | [Github](https://github.com/Vision-CAIR/MiniGPT-Med) |
| [**GPT-4o System Card**](https://cdn.openai.com/gpt-4o-system-card.pdf) <br> | OpenAI | 2024-08 | - |
| ![Star](https://img.shields.io/github/stars/Alpha-VLLM/Lumina-mGPT.svg?style=social&label=Star) <br> [**Lumina-mGPT: Flexible Photorealistic Autoregressive Text-to-Image Generation**](https://doi.org/10.1007/s11263-026-02795-2) <br> | IJCV | 2024-08 | [Github](https://github.com/Alpha-VLLM/Lumina-mGPT) |
| [**MLeVLM: Improve Multi-level Progressive Capabilities based on Multimodal Large Language Model for Medical Visual Question Answering**](https://aclanthology.org/2024.findings-acl.296/) <br> | ACL Findings | 2024-08 | [Project](https://github.com/yanyuanOO/MLeVLM) |
| ![Star](https://img.shields.io/github/stars/bigai-ai/QA-Synthesizer.svg?style=social&label=Star) <br> [**On Domain-Adaptive Post-Training for Multimodal Large Language Models**](https://doi.org/10.18653/v1/2025.findings-emnlp.17) <br> | EMNLP Findings | 2024-11 | [Github](https://github.com/bigai-ai/QA-Synthesizer) |
| ![Star](https://img.shields.io/github/stars/wisper12933/GA-Rollback.svg?style=social&label=Star) <br> [**Generator-Assistant Stepwise Rollback Framework for Large Language Model Agent**](https://doi.org/10.18653/v1/2025.emnlp-main.892) <br> | EMNLP | 2025-03 | [Github](https://github.com/wisper12933/GA-Rollback) |

### <a id="restoration-and-vision-baselines">Restoration and vision baselines</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Image Super-Resolution Using Deep Convolutional Networks**](https://doi.org/10.1109/TPAMI.2015.2439281) <br> | TPAMI | 2014-12 | [Project](https://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html) |
| ![Star][s290] <br> [**Single Image Super-Resolution From Transformed Self-Exemplars**](https://openaccess.thecvf.com/content_cvpr_2015/html/Huang_Single_Image_Super-Resolution_2015_CVPR_paper.html) <br> | CVPR | 2015-06 | [Github](https://github.com/jbhuang0604/SelfExSR) |
| [**LIME: A Method for Low-light IMage Enhancement**](https://doi.org/10.1145/2964284.2967188) <br> | ACM MM | 2016-05 | [Project](https://sites.google.com/view/xjguo/lime) |
| ![Star][s291] <br> [**A Holistic Approach to Cross-Channel Image Noise Modeling and Its Application to Image Denoising**](https://openaccess.thecvf.com/content_cvpr_2016/html/Nam_A_Holistic_Approach_CVPR_2016_paper.html) <br> | CVPR | 2016-06 | [Github](https://github.com/woozzu/ccnoise) |
| ![Star](https://img.shields.io/github/stars/cszn/DnCNN.svg?style=social&label=Star) <br> [**Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising**](https://doi.org/10.1109/tip.2017.2662206) <br> | TIP | 2016-08 | [Github](https://github.com/cszn/DnCNN) |
| ![Star][s292] <br> [**Deep Joint Rain Detection and Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html) <br> | CVPR | 2016-09 | [Github](https://github.com/ZhangXinNan/RainDetectionAndRemoval) |
| ![Star][s293] <br> [**Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring**](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html) <br> | CVPR | 2016-12 | [Github](https://github.com/SeungjunNah/DeepDeblur_release) |
| [**LIME: Low-Light Image Enhancement via Illumination Map Estimation**](https://doi.org/10.1109/TIP.2016.2639450) <br> | TIP | 2016-12 | [Project](https://sites.google.com/view/xjguo/lime) |
| ![Star][s294] <br> [**Image De-Raining Using a Conditional Generative Adversarial Network**](https://doi.org/10.1109/tcsvt.2019.2920407) <br> | TCSVT | 2017-01 | [Github](https://github.com/hezhangsprinter/ID-CGAN) |
| [**DesnowNet: Context-Aware Deep Network for Snow Removal**](https://doi.org/10.1109/TIP.2018.2806202) <br> | TIP | 2017-08 | [Project](https://sites.google.com/view/yunfuliu/desnownet) |
| ![Star][s296] <br> [**Attentive Generative Adversarial Network for Raindrop Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html) <br> | CVPR | 2017-11 | [Github](https://github.com/rui1996/DeRaindrop) |
| ![Star][s299] <br> [**Deep Retinex Decomposition for Low-Light Enhancement**](https://daooshee.github.io/BMVC2018website/chen_bmvc18.pdf) <br> | BMVC | 2018-08 | [Github](https://github.com/weichen582/RetinexNet) |
| ![Star](https://img.shields.io/github/stars/xinntao/ESRGAN.svg?style=social&label=Star) <br> [**ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks**](https://doi.org/10.1007/978-3-030-11021-5_5) <br> | ECCVW | 2018-09 | [Github](https://github.com/xinntao/ESRGAN) |
| ![Star][s300] <br> [**Heavy Rain Image Restoration: Integrating Physics Model and Conditional Adversarial Learning**](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Heavy_Rain_Image_Restoration_Integrating_Physics_Model_and_Conditional_Adversarial_CVPR_2019_paper.html) <br> | CVPR | 2019-04 | [Github](https://github.com/liruoteng/HeavyRainRemoval) |
| ![Star][s301] <br> [**Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model**](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) <br> | ICCV | 2019-04 | [Github](https://github.com/csjcai/RealSR) |
| ![Star][s302] <br> [**Human-Aware Motion Deblurring**](https://openaccess.thecvf.com/content_ICCV_2019/html/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.html) <br> | ICCV | 2019-10 | [Github](https://github.com/joanshen0508/HA_deblur) |
| ![Star][s274] <br> [**U2Fusion: A Unified Unsupervised Image Fusion Network**](https://hanna-xu.github.io/files/TPAMI_U2Fusion.pdf) <br> | TPAMI | 2020-07 | [Github](https://github.com/hanna-xu/U2Fusion) |
| ![Star][s303] <br> [**Component Divide-and-Conquer for Real-World Image Super-Resolution**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/471_ECCV_2020_paper.php) <br> | ECCV | 2020-08 | [Github](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution) |
| ![Star](https://img.shields.io/github/stars/yinboc/liif.svg?style=social&label=Star) <br> [**Learning Continuous Image Representation With Local Implicit Image Function**](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Learning_Continuous_Image_Representation_With_Local_Implicit_Image_Function_CVPR_2021_paper.html) <br> | CVPR | 2020-12 | [Github](https://github.com/yinboc/liif) |
| ![Star][s305] <br> [**Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement**](https://doi.org/10.1109/tip.2021.3050850) <br> | TIP | 2021-01 | [Github](https://github.com/flyywh/SGM-Low-Light) |
| ![Star](https://img.shields.io/github/stars/swz30/MPRNet.svg?style=social&label=Star) <br> [**Multi-Stage Progressive Image Restoration**](https://openaccess.thecvf.com/content/CVPR2021/html/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.html) <br> | CVPR | 2021-02 | [Github](https://github.com/swz30/MPRNet) |
| [**Image Super-Resolution Via Iterative Refinement**](https://doi.org/10.1109/tpami.2022.3204461) <br> | TPAMI | 2021-04 | [Project](https://iterative-refinement.github.io/) |
| ![Star](https://img.shields.io/github/stars/ZhendongWang6/Uformer.svg?style=social&label=Star) <br> [**Uformer: A General U-Shaped Transformer for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Uformer_A_General_U-Shaped_Transformer_for_Image_Restoration_CVPR_2022_paper.html) <br> | CVPR | 2021-06 | [Github](https://github.com/ZhendongWang6/Uformer) |
| ![Star][s306] <br> [**From Synthetic to Real: Image Dehazing Collaborating with Unlabeled Real Data**](https://doi.org/10.1145/3474085.3475331) <br> | ACM MM | 2021-08 | [Github](https://github.com/liuye123321/DMT-Net) |
| ![Star](https://img.shields.io/github/stars/swz30/Restormer.svg?style=social&label=Star) <br> [**Restormer: Efficient Transformer for High-Resolution Image Restoration**](https://openaccess.thecvf.com/content/CVPR2022/html/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.html) <br> | CVPR | 2021-11 | [Github](https://github.com/swz30/Restormer) |
| ![Star][s275] <br> [**PIAFusion: A progressive infrared and visible image fusion network based on illumination aware**](https://doi.org/10.1016/j.inffus.2022.03.007) <br> | Information Fusion | 2022-03 | [Github](https://github.com/Linfeng-Tang/PIAFusion) |
| ![Star][s276] <br> [**Target-Aware Dual Adversarial Learning and a Multi-Scenario Multi-Modality Benchmark To Fuse Infrared and Visible for Object Detection**](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) <br> | CVPR | 2022-03 | [Github](https://github.com/JinyuanLiu-CV/TarDAL) |
| ![Star](https://img.shields.io/github/stars/megvii-research/NAFNet.svg?style=social&label=Star) <br> [**Simple Baselines for Image Restoration**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3043_ECCV_2022_paper.php) <br> | ECCV | 2022-04 | [Github](https://github.com/megvii-research/NAFNet) |
| ![Star][s277] <br> [**Unsupervised Misaligned Infrared and Visible Image Fusion via Cross-Modality Image Generation and Registration**](https://www.ijcai.org/proceedings/2022/487) <br> | IJCAI | 2022-05 | [Github](https://github.com/wdhudiekou/UMF-CMGR) |
| ![Star](https://img.shields.io/github/stars/XLearning-SCU/2022-CVPR-AirNet.svg?style=social&label=Star) <br> [**All-in-One Image Restoration for Unknown Corruption**](https://openaccess.thecvf.com/content/CVPR2022/html/Li_All-in-One_Image_Restoration_for_Unknown_Corruption_CVPR_2022_paper.html) <br> | CVPR | 2022-06 | [Github](https://github.com/XLearning-SCU/2022-CVPR-AirNet) |
| ![Star][s307] <br> [**Not Just Streaks: Towards Ground Truth for Single Image Deraining**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1506_ECCV_2022_paper.php) <br> | ECCV | 2022-06 | [Github](https://github.com/UCLA-VMG/GT-RAIN) |
| ![Star][s271] <br> [**Unbiased Multi-Modality Guidance for Image Inpainting**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5256_ECCV_2022_paper.php) <br> | ECCV | 2022-08 | [Github](https://github.com/yeates/MMT) |
| ![Star][s278] <br> [**ReCoNet: Recurrent Correction Network for Fast and Efficient Multi-Modality Image Fusion**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3864_ECCV_2022_paper.php) <br> | ECCV | 2022-10 | [Github](https://github.com/dlut-dimt/ReCoNet) |
| ![Star][s279] <br> [**CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) <br> | CVPR | 2022-11 | [Github](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) |
| ![Star](https://img.shields.io/github/stars/Algolzw/image-restoration-sde.svg?style=social&label=Star) <br> [**Image Restoration with Mean-Reverting Stochastic Differential Equations**](https://proceedings.mlr.press/v202/luo23b.html) <br> | ICML | 2023-01 | [Github](https://github.com/Algolzw/image-restoration-sde) |
| ![Star][s280] <br> [**DDFM: Denoising Diffusion Model for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DDFM_Denoising_Diffusion_Model_for_Multi-Modality_Image_Fusion_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/Zhaozixiang1228/MMIF-DDFM) |
| ![Star][s272] <br> [**DiffIR: Efficient Diffusion Model for Image Restoration**](https://openaccess.thecvf.com/content/ICCV2023/html/Xia_DiffIR_Efficient_Diffusion_Model_for_Image_Restoration_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/Zj-BinXia/DiffIR) |
| ![Star](https://img.shields.io/github/stars/IceClear/StableSR.svg?style=social&label=Star) <br> [**Exploiting Diffusion Prior for Real-World Image Super-Resolution**](https://doi.org/10.1007/s11263-024-02168-7) <br> | IJCV | 2023-05 | [Github](https://github.com/IceClear/StableSR) |
| ![Star](https://img.shields.io/github/stars/TaoWangzj/GridFormer.svg?style=social&label=Star) <br> [**GridFormer: Residual Dense Transformer with Grid Structure for Image Restoration in Adverse Weather Conditions**](https://doi.org/10.1007/s11263-024-02056-0) <br> | IJCV | 2023-05 | [Github](https://github.com/TaoWangzj/GridFormer) |
| ![Star](https://img.shields.io/github/stars/lyh-18/DegAE_DegradationAutoencoder.svg?style=social&label=Star) <br> [**DegAE: A New Pretraining Paradigm for Low-Level Vision**](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_DegAE_A_New_Pretraining_Paradigm_for_Low-Level_Vision_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/lyh-18/DegAE_DegradationAutoencoder) |
| ![Star][s281] <br> [**MetaFusion: Infrared and Visible Image Fusion via Meta-Feature Embedding From Object Detection**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_MetaFusion_Infrared_and_Visible_Image_Fusion_via_Meta-Feature_Embedding_From_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/wdzhao123/MetaFusion) |
| ![Star][s282] <br> [**MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion**](https://hanna-xu.github.io/files/TPAMI_MURF.pdf) <br> | TPAMI | 2023-06 | [Github](https://github.com/hanna-xu/MURF) |
| ![Star](https://img.shields.io/github/stars/va1shn9v/PromptIR.svg?style=social&label=Star) <br> [**PromptIR: Prompting for All-in-One Image Restoration**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/e187897ed7780a579a0d76fd4a35d107-Abstract-Conference.html) <br> | NeurIPS | 2023-06 | [Github](https://github.com/va1shn9v/PromptIR) |
| ![Star](https://img.shields.io/github/stars/lyh-18/PromptGIP.svg?style=social&label=Star) <br> [**Unifying Image Processing as Visual Prompting Question Answering**](https://icml.cc/virtual/2024/poster/34237) <br> | ICML | 2023-10 | [Github](https://github.com/lyh-18/PromptGIP) |
| ![Star](https://img.shields.io/github/stars/ChunmingHe/Reti-Diff.svg?style=social&label=Star) <br> [**Reti-Diff: Illumination Degradation Image Restoration with Retinex-based Latent Diffusion Model**](https://iclr.cc/virtual/2025/poster/28550) <br> | ICLR | 2023-11 | [Github](https://github.com/ChunmingHe/Reti-Diff) |
| ![Star](https://img.shields.io/github/stars/iSEE-Laboratory/DiffUIR.svg?style=social&label=Star) <br> [**Selective Hourglass Mapping for Universal Image Restoration Based on Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Zheng_Selective_Hourglass_Mapping_for_Universal_Image_Restoration_Based_on_Diffusion_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/iSEE-Laboratory/DiffUIR) |
| ![Star][s283] <br> [**Diff-IF: Multi-modality image fusion via diffusion model with fusion knowledge prior**](https://doi.org/10.1016/j.inffus.2024.102450) <br> | Information Fusion | 2024-05 | [Github](https://github.com/XunpengYi/Diff-IF) |
| ![Star](https://img.shields.io/github/stars/zhoushen1/MEASNet.svg?style=social&label=Star) <br> [**Multi-Expert Adaptive Selection: Task-Balancing for All-in-One Image Restoration**](https://doi.org/10.1109/tcsvt.2024.3516074) <br> | TCSVT | 2024-07 | [Github](https://github.com/zhoushen1/MEASNet) |
| ![Star](https://img.shields.io/github/stars/chxy95/GenLV.svg?style=social&label=Star) <br> [**Learning A Low-Level Vision Generalist via Visual Task Prompt**](https://doi.org/10.1145/3664647.3681621) <br> | ACM MM | 2024-08 | [Github](https://github.com/chxy95/GenLV) |
| [**Data-free Distillation with Degradation-prompt Diffusion for Multi-weather Image Restoration**](https://arxiv.org/abs/2409.03455) <br> | arXiv | 2024-09 | - |
| [**Large Foundation Model Empowered Discriminative Underwater Image Enhancement**](https://doi.org/10.1109/tgrs.2025.3525962) <br> | TGRS | 2025-01 | [Gitee](https://gitee.com/wanghaoupc/UIE_SAM) |
| [**BIR-Adapter: A parameter-efficient diffusion adapter for blind image restoration**](https://doi.org/10.1016/j.patcog.2026.113824) <br> | PR | 2025-09 | - |
| ![Star](https://img.shields.io/github/stars/DragonisCV/RAM.svg?style=social&label=Star) <br> [**RAM++: Robust Representation Learning via Adaptive Mask for All-in-One Image Restoration**](https://arxiv.org/abs/2509.12039) <br> | arXiv | 2025-09 | [Github](https://github.com/DragonisCV/RAM) |
| [**Generative Image Restoration and Super-Resolution using Physics-Informed Synthetic Data for Scanning Tunneling Microscopy**](https://arxiv.org/abs/2510.25921) <br> | arXiv | 2025-10 | [Project](https://github.com/RitAreaSciencePark/physics-informed-stm-restoration) |
| [**Improving Robustness of Vision-Language-Action Models by Restoring Corrupted Visual Inputs**](https://arxiv.org/abs/2602.01158) <br> | arXiv | 2026-02 | [HuggingFace](https://huggingface.co/collections/AIRLab-POLIMI/corruption-restoration-transformer) |

### <a id="other-related-work">Other related work</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/NiFangBaAGe/Explicit-Visual-Prompt.svg?style=social&label=Star) <br> [**Explicit Visual Prompting for Low-Level Structure Segmentations**](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_Explicit_Visual_Prompting_for_Low-Level_Structure_Segmentations_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/NiFangBaAGe/Explicit-Visual-Prompt) |
| ![Star](https://img.shields.io/github/stars/xinwei666/MMGenerativeIR.svg?style=social&label=Star) <br> [**Generative Multi-Modal Knowledge Retrieval with Large Language Models**](https://doi.org/10.1609/aaai.v38i17.29837) <br> | AAAI | 2024-01 | [Github](https://github.com/xinwei666/MMGenerativeIR) |
| ![Star](https://img.shields.io/github/stars/liyongqi67/GRACE.svg?style=social&label=Star) <br> [**Generative Cross-Modal Retrieval: Memorizing Images in Multimodal Language Models for Retrieval and Beyond**](https://aclanthology.org/2024.acl-long.639/) <br> | ACL | 2024-02 | [Github](https://github.com/liyongqi67/GRACE) |
| ![Star](https://img.shields.io/github/stars/lxtGH/OMG-Seg.svg?style=social&label=Star) <br> [**OMG-LLaVA: Bridging Image-level, Object-level, Pixel-level Reasoning and Understanding**](https://neurips.cc/virtual/2024/poster/94820) <br> | NeurIPS | 2024-06 | [Github](https://github.com/lxtGH/OMG-Seg) |
| [**ForgeryGPT: A Multimodal LLM for Interpretable Image Forgery Detection and Localization**](https://signalprocessingsociety.org/publications-resources/ieee-transactions-image-processing/2026/09/forgerygpt-multimodal-llm-interpretable-image-forgery-detection-and-localization) <br> | TIP | 2024-10 | - |
| ![Star](https://img.shields.io/github/stars/tonyckc/P2-LLM-code.svg?style=social&label=Star) <br> [**Large Language Models for Lossless Image Compression: Next-Pixel Prediction in Language Space is All You Need**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119033) <br> | NeurIPS | 2024-11 | [Github](https://github.com/tonyckc/P2-LLM-code) |
| ![Star][s311] <br> [**StoryTeller: Improving Long Video Description through Global Audio-Visual Character Identification**](https://arxiv.org/abs/2411.07076) <br> | arXiv | 2024-11 | [Github](https://github.com/hyc2026/StoryTeller) |
| [**Scene Text Detection in Foggy Weather Utilizing Knowledge Distillation of Diffusion Models**](https://doi.org/10.1109/lsp.2025.3540371) <br> | SPL | 2025-02 | - |
| ![Star](https://img.shields.io/github/stars/willemeng/VLScene.svg?style=social&label=Star) <br> [**VLScene: Vision-Language Guidance Distillation for Camera-Based 3D Semantic Scene Completion**](https://doi.org/10.1609/aaai.v39i8.32841) <br> | AAAI | 2025-02 | [Github](https://github.com/willemeng/VLScene) |
| ![Star](https://img.shields.io/github/stars/BRAIN-Lab-AI/SegVLM.svg?style=social&label=Star) <br> [**SegVLM: Deformable attentive visual enhancement for referring image segmentation using vision-language model**](https://doi.org/10.1016/j.neunet.2026.109721) <br> | Neural Networks | 2025-05 | [Github](https://github.com/BRAIN-Lab-AI/SegVLM) |
| ![Star](https://img.shields.io/github/stars/facebookresearch/DepthLM_Official.svg?style=social&label=Star) <br> [**DepthLM: Metric Depth From Vision Language Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d98405b2aff29aef4b4b92a42559478e-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/facebookresearch/DepthLM_Official) |
| ![Star](https://img.shields.io/github/stars/xauat-liushipeng/D2S.svg?style=social&label=Star) <br> [**Describe-to-Score: A text-guided framework for image complexity assessment**](https://doi.org/10.1016/j.patcog.2026.114549) <br> | PR | 2025-09 | [Github](https://github.com/xauat-liushipeng/D2S) |
| [**Generative Editing in the Joint Vision-Language Space for Zero-Shot Composed Image Retrieval**](https://arxiv.org/abs/2512.01636) <br> | arXiv | 2025-12 | - |
| ![Star][s288] <br> [**Lang3D-XL: Language Embedded 3D Gaussians for Large-scale Scenes**](https://doi.org/10.1145/3757377.3763973) <br> | SIGGRAPH Asia | 2025-12 | [Github](https://github.com/TAU-VAILab/Lang3D-XL) |
| [**LP-LLM: End-to-End Real-World Degraded License Plate Text Recognition via Large Multimodal Models**](https://arxiv.org/abs/2601.09116) <br> | arXiv | 2026-01 | - |
| [**Detecting Deepfakes with Multivariate Soft Blending and CLIP-based Image-Text Alignment**](https://arxiv.org/abs/2602.15903) <br> | arXiv | 2026-02 | - |
| [**FOCA: Frequency-Oriented Cross-Domain Forgery Detection, Localization and Explanation via Multi-Modal Large Language Model**](https://doi.org/10.1109/icassp55912.2026.11463826) <br> | ICASSP | 2026-02 | - |
| [**ForgeryVCR: Visual-Centric Reasoning via Efficient Forensic Tools in MLLMs for Image Forgery Detection and Localization**](https://doi.org/10.1145/3767308.3836185) <br> | ACM MM | 2026-02 | [Project](https://youqiwong.github.io/projects/ForgeryVCR/) |
| ![Star](https://img.shields.io/github/stars/marco-willi/clip-cues.svg?style=social&label=Star) <br> [**Synthetic Image Detection with CLIP: Understanding and Assessing Predictive Cues**](https://doi.org/10.1016/j.array.2026.101222) <br> | Array | 2026-02 | [Github](https://github.com/marco-willi/clip-cues) |
| ![Star](https://img.shields.io/github/stars/ant-research/TextShield.svg?style=social&label=Star) <br> [**TextShield-R1: Reinforced Reasoning for Tampered Text Detection**](https://doi.org/10.1609/aaai.v40i10.37814) <br> | AAAI | 2026-02 | [Github](https://github.com/ant-research/TextShield) |
| [**Universal Anti-forensics Attack against Image Forgery Detection via Multi-modal Guidance**](https://arxiv.org/abs/2602.06530) <br> | arXiv | 2026-02 | - |
| [**Generalizable Detection of AI Generated Images with Large Models and Fuzzy Decision Tree**](https://doi.org/10.1109/ICME66108.2026.11791909) <br> | ICME | 2026-03 | - |
| ![Star](https://img.shields.io/github/stars/jzh15/SpatialStack.svg?style=social&label=Star) <br> [**SpatialStack: Layered Geometry-Language Fusion for 3D VLM Spatial Reasoning**](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_SpatialStack_Layered_Geometry-Language_Fusion_for_3D_VLM_Spatial_Reasoning_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/jzh15/SpatialStack) |
| [**When Detectors Forget Forensics: Blocking Semantic Shortcuts for Generalizable AI-Generated Image Detection**](https://arxiv.org/abs/2603.09242) <br> | arXiv | 2026-03 | - |
| ![Star][s316] <br> [**Rethinking Cross-Domain Evaluation for Face Forgery Detection with Semantic Fine-grained Alignment and Mixture-of-Experts**](https://arxiv.org/abs/2604.21478) <br> | arXiv | 2026-04 | [Github](https://github.com/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts) |

[s1]: https://img.shields.io/github/stars/IceClear/CLIP-IQA.svg?style=social&label=Star
[s2]: https://img.shields.io/github/stars/zwx8981/LIQE.svg?style=social&label=Star
[s3]: https://img.shields.io/github/stars/haotian-liu/LLaVA.svg?style=social&label=Star
[s4]: https://img.shields.io/github/stars/miccunifi/QualiCLIP.svg?style=social&label=Star
[s5]: https://img.shields.io/github/stars/XPixelGroup/DepictQA.svg?style=social&label=Star
[s6]: https://img.shields.io/github/stars/shallowdream204/LoRA-IR.svg?style=social&label=Star
[s7]: https://img.shields.io/github/stars/om-ai-lab/ImageRAG.svg?style=social&label=Star
[s8]: https://img.shields.io/github/stars/LowLevelAI/GPP-LLIE.svg?style=social&label=Star
[s9]: https://img.shields.io/github/stars/mrluin/UniRestorer.svg?style=social&label=Star
[s10]: https://img.shields.io/github/stars/JunFu1995/CLIP-DQA.svg?style=social&label=Star
[s11]: https://img.shields.io/github/stars/TianyuCodings/EdiVal.svg?style=social&label=Star
[s12]: https://img.shields.io/github/stars/Roveer/Patch-Based-Adapter.svg?style=social&label=Star
[s13]: https://img.shields.io/github/stars/EthanLiang99/Zoom-IQA.svg?style=social&label=Star
[s14]: https://img.shields.io/github/stars/YMlinfeng/MST-CLIPIQA.svg?style=social&label=Star
[s15]: https://img.shields.io/github/stars/hakan-emre-gedik/ReLIQS.svg?style=social&label=Star
[s16]: https://img.shields.io/github/stars/narthchin/Tool-IQA.svg?style=social&label=Star
[s17]: https://img.shields.io/github/stars/zzaiyan/CoRE-UIR.svg?style=social&label=Star
[s18]: https://img.shields.io/github/stars/jzhws/LLaVA-Assessor.svg?style=social&label=Star
[s19]: https://img.shields.io/github/stars/Hitly3015/HIFC-IQA.svg?style=social&label=Star
[s20]: https://img.shields.io/github/stars/jiangyitong/AutoDIR.svg?style=social&label=Star
[s21]: https://img.shields.io/github/stars/Algolzw/daclip-uir.svg?style=social&label=Star
[s22]: https://img.shields.io/github/stars/cswry/SeeSR.svg?style=social&label=Star
[s23]: https://img.shields.io/github/stars/xianggkl/VLU-Net.svg?style=social&label=Star
[s24]: https://img.shields.io/github/stars/sxfly99/FGResQ.svg?style=social&label=Star
[s25]: https://img.shields.io/github/stars/Young-spec-design/Image-Fusion-Network.svg?style=social&label=Star
[s26]: https://img.shields.io/github/stars/nathan66666/DACESR.svg?style=social&label=Star
[s27]: https://img.shields.io/github/stars/sunwei925/LEIQ-Assessor.svg?style=social&label=Star
[s28]: https://img.shields.io/github/stars/ZhexinLiang/CLIP-LIT.svg?style=social&label=Star
[s29]: https://img.shields.io/github/stars/open-mmlab/PowerPaint.svg?style=social&label=Star
[s30]: https://img.shields.io/github/stars/hejh8/CFWD.svg?style=social&label=Star
[s31]: https://img.shields.io/github/stars/OUCVisionGroup/CLIP-UIE.svg?style=social&label=Star
[s32]: https://img.shields.io/github/stars/wzczc/CLIP-AGIQA.svg?style=social&label=Star
[s33]: https://img.shields.io/github/stars/House-yuyu/Perceive-IR.svg?style=social&label=Star
[s34]: https://img.shields.io/github/stars/hey-it-s-me/CoRPLE.svg?style=social&label=Star
[s35]: https://img.shields.io/github/stars/jiaqixuac/WResVLM.svg?style=social&label=Star
[s36]: https://img.shields.io/github/stars/igor-morawski/tmm-sem.svg?style=social&label=Star
[s37]: https://img.shields.io/github/stars/Ave001025/UIE_CLIP.svg?style=social&label=Star
[s38]: https://img.shields.io/github/stars/ZhehuiWu/MP-HSIR.svg?style=social&label=Star
[s39]: https://img.shields.io/github/stars/BRAIN-Lab-AI/UDAN-CLIP.svg?style=social&label=Star
[s40]: https://img.shields.io/github/stars/ywxjm/DehazeSB.svg?style=social&label=Star
[s41]: https://img.shields.io/github/stars/xiao-mi-d/Q-CLIP.svg?style=social&label=Star
[s42]: https://img.shields.io/github/stars/yahya-ben/mplug2-vp-for-nriqa.svg?style=social&label=Star
[s43]: https://img.shields.io/github/stars/TomasDelaney/S3-CLIP.svg?style=social&label=Star
[s44]: https://img.shields.io/github/stars/FluoCLIP/FluoCLIP.svg?style=social&label=Star
[s45]: https://img.shields.io/github/stars/CHT05017/ICAIS26-SimonSR.svg?style=social&label=Star
[s46]: https://img.shields.io/github/stars/salesforce/LAVIS.svg?style=social&label=Star
[s47]: https://img.shields.io/github/stars/microsoft/LLaVA-Med.svg?style=social&label=Star
[s48]: https://img.shields.io/github/stars/JIA-Lab-research/LISA.svg?style=social&label=Star
[s49]: https://img.shields.io/github/stars/JIA-Lab-research/LLMGA.svg?style=social&label=Star
[s50]: https://img.shields.io/github/stars/Q-Future/Q-Instruct.svg?style=social&label=Star
[s51]: https://img.shields.io/github/stars/Q-Future/Q-Align.svg?style=social&label=Star
[s52]: https://img.shields.io/github/stars/jianzongwu/Language-Driven-Video-Inpainting.svg?style=social&label=Star
[s53]: https://img.shields.io/github/stars/IntMeGroup/UniProcessor.svg?style=social&label=Star
[s54]: https://img.shields.io/github/stars/SkyworkAI/Vitron.svg?style=social&label=Star
[s55]: https://img.shields.io/github/stars/robbyant-research/MagicQuill.svg?style=social&label=Star
[s56]: https://img.shields.io/github/stars/zhiyuanyou/DeQA-Score.svg?style=social&label=Star
[s57]: https://img.shields.io/github/stars/nonwhy/PURE.svg?style=social&label=Star
[s58]: https://img.shields.io/github/stars/LYL1015/JarvisIR.svg?style=social&label=Star
[s59]: https://img.shields.io/github/stars/yeppp27/Q-Adapt.svg?style=social&label=Star
[s60]: https://img.shields.io/github/stars/niladridutt/monetGPT.svg?style=social&label=Star
[s61]: https://img.shields.io/github/stars/aimagelab/DICE.svg?style=social&label=Star
[s62]: https://img.shields.io/github/stars/LYL1015/JarvisArt.svg?style=social&label=Star
[s63]: https://img.shields.io/github/stars/Junboooo/RealSR-R1.svg?style=social&label=Star
[s64]: https://img.shields.io/github/stars/alibaba/landmark-tokenized-dit.svg?style=social&label=Star
[s65]: https://img.shields.io/github/stars/zhiyuanyou/PhotoFramer-Code.svg?style=social&label=Star
[s66]: https://img.shields.io/github/stars/ZhangHuixin1103/Task-Transfer-VICL-VLMs.svg?style=social&label=Star
[s67]: https://img.shields.io/github/stars/jqtangust/Robust-R1.svg?style=social&label=Star
[s68]: https://img.shields.io/github/stars/YuxuanJJ/Q-Tacit.svg?style=social&label=Star
[s69]: https://img.shields.io/github/stars/wesar1/UniEditBench.svg?style=social&label=Star
[s70]: https://img.shields.io/github/stars/OpenVeraTeam/VeraRetouch.svg?style=social&label=Star
[s71]: https://img.shields.io/github/stars/IntMeGroup/EditRefiner.svg?style=social&label=Star
[s72]: https://img.shields.io/github/stars/NothingIknow/VLM-CC.svg?style=social&label=Star
[s73]: https://img.shields.io/github/stars/OpenDFM/Image_Edit_Agent.svg?style=social&label=Star
[s74]: https://img.shields.io/github/stars/ShareLab-SII/UniAR.svg?style=social&label=Star
[s75]: https://img.shields.io/github/stars/nianbai006/SDG.svg?style=social&label=Star
[s76]: https://img.shields.io/github/stars/zibuyu-02/IQA-T1.svg?style=social&label=Star
[s77]: https://img.shields.io/github/stars/AdityaJoglekar/Ortho2CAD.svg?style=social&label=Star
[s78]: https://img.shields.io/github/stars/heli-qi/EORestore-Agent.svg?style=social&label=Star
[s79]: https://img.shields.io/github/stars/ggaojian/PrimitiveCAD.svg?style=social&label=Star
[s80]: https://img.shields.io/github/stars/CUHK-AIM-Group/UniField_plusplus.svg?style=social&label=Star
[s81]: https://img.shields.io/github/stars/google-research/adapter-bert.svg?style=social&label=Star
[s82]: https://img.shields.io/github/stars/microsoft/LoRA.svg?style=social&label=Star
[s83]: https://img.shields.io/github/stars/google-research/google-research.svg?style=social&label=Star
[s84]: https://img.shields.io/github/stars/hhb072/MPerceiver-Code.svg?style=social&label=Star
[s85]: https://img.shields.io/github/stars/zht8506/UniQA.svg?style=social&label=Star
[s86]: https://img.shields.io/github/stars/Kaiwen-Zhu/AgenticIR.svg?style=social&label=Star
[s87]: https://img.shields.io/github/stars/chingheng0808/PromptHSI.svg?style=social&label=Star
[s88]: https://img.shields.io/github/stars/QianfengY/TVI-Derain.svg?style=social&label=Star
[s89]: https://img.shields.io/github/stars/ZJU4HealthCare/HealthGPT.svg?style=social&label=Star
[s90]: https://img.shields.io/github/stars/bryanswkim/Chain-of-Zoom.svg?style=social&label=Star
[s91]: https://img.shields.io/github/stars/Mr-Bamboo/SeG-SR.svg?style=social&label=Star
[s92]: https://img.shields.io/github/stars/mingcv/TADiSR.svg?style=social&label=Star
[s93]: https://img.shields.io/github/stars/drkkgy/NR_IQA_AGM.svg?style=social&label=Star
[s94]: https://img.shields.io/github/stars/Jiabo-Liu/CLIPPan.svg?style=social&label=Star
[s95]: https://img.shields.io/github/stars/RedMediaTech/ODTSR.svg?style=social&label=Star
[s96]: https://img.shields.io/github/stars/2kxx/Q-Scorer.svg?style=social&label=Star
[s97]: https://img.shields.io/github/stars/makinyilmaz/Edit2Restore.svg?style=social&label=Star
[s98]: https://img.shields.io/github/stars/IntMeGroup/EditHF.svg?style=social&label=Star
[s99]: https://img.shields.io/github/stars/cgqzsyc/Real-world_MRI_Denoising.svg?style=social&label=Star
[s100]: https://img.shields.io/github/stars/saic-fi/RAR.svg?style=social&label=Star
[s101]: https://img.shields.io/github/stars/shreshthsaini/Beyond8Bits.svg?style=social&label=Star
[s102]: https://img.shields.io/github/stars/GeorgeMLP/sketch_edit.svg?style=social&label=Star
[s103]: https://img.shields.io/github/stars/swarna96/DAL-PCQA.svg?style=social&label=Star
[s104]: https://img.shields.io/github/stars/sunwei925/DroneIQA-VLE.svg?style=social&label=Star
[s105]: https://img.shields.io/github/stars/liujianpu/PTFuse.svg?style=social&label=Star
[s106]: https://img.shields.io/github/stars/suleymanaslan/imir.svg?style=social&label=Star
[s107]: https://img.shields.io/github/stars/itu-biai/agentic-ct-iqa.svg?style=social&label=Star
[s108]: https://img.shields.io/github/stars/mrluin/TextualDegRemoval.svg?style=social&label=Star
[s109]: https://img.shields.io/github/stars/mv-lab/InstructIR.svg?style=social&label=Star
[s110]: https://img.shields.io/github/stars/zh460045050/V2L-Tokenizer.svg?style=social&label=Star
[s111]: https://img.shields.io/github/stars/hao1635/LEDA.svg?style=social&label=Star
[s112]: https://img.shields.io/github/stars/alwaysuu/CLIPDenoising.svg?style=social&label=Star
[s113]: https://img.shields.io/github/stars/bytetriper/LM4LV.svg?style=social&label=Star
[s114]: https://img.shields.io/github/stars/RongxinL/CyclicPrompt.svg?style=social&label=Star
[s115]: https://img.shields.io/github/stars/PKU-YuanGroup/ImgEdit.svg?style=social&label=Star
[s116]: https://img.shields.io/github/stars/mskimS2/GuideCAD.svg?style=social&label=Star
[s117]: https://img.shields.io/github/stars/W2GenAI-Lab/LucidFlux.svg?style=social&label=Star
[s118]: https://img.shields.io/github/stars/Programmergg/FAPE-IR.svg?style=social&label=Star
[s119]: https://img.shields.io/github/stars/itu-biai/medsiglip-ldct-iqa.svg?style=social&label=Star
[s120]: https://img.shields.io/github/stars/yousranb/CT-DEGRADBENCH.svg?style=social&label=Star
[s121]: https://img.shields.io/github/stars/xjcong404/CMDiff.svg?style=social&label=Star
[s122]: https://img.shields.io/github/stars/fanamber831/DCMPC-Net.svg?style=social&label=Star
[s123]: https://img.shields.io/github/stars/Cad-Kernel/MIRAGE-CAD.svg?style=social&label=Star
[s124]: https://img.shields.io/github/stars/lolo123-123/VGCap.svg?style=social&label=Star
[s125]: https://img.shields.io/github/stars/zipengxuc/StylerDALLE.svg?style=social&label=Star
[s126]: https://img.shields.io/github/stars/alexlai2860/SnowMaster.svg?style=social&label=Star
[s127]: https://img.shields.io/github/stars/xuanyuzhang21/VQ-Insight.svg?style=social&label=Star
[s128]: https://img.shields.io/github/stars/jzhws/VisualQualityAssessment-RL-Trainer.svg?style=social&label=Star
[s129]: https://img.shields.io/github/stars/bytedance/EvoQuality.svg?style=social&label=Star
[s130]: https://img.shields.io/github/stars/apple-aiml-research/ml-unigen.svg?style=social&label=Star
[s131]: https://img.shields.io/github/stars/JIA-Lab-research/RePlan.svg?style=social&label=Star
[s132]: https://img.shields.io/github/stars/aba122/Q-Hawkeye.svg?style=social&label=Star
[s133]: https://img.shields.io/github/stars/langmanbusi/CoCoEdit.svg?style=social&label=Star
[s134]: https://img.shields.io/github/stars/xsyshuishui/Opera.svg?style=social&label=Star
[s135]: https://img.shields.io/github/stars/Stability-AI/Stable-Layers.svg?style=social&label=Star
[s136]: https://img.shields.io/github/stars/PolyX-Research/Robust-U1.svg?style=social&label=Star
[s137]: https://img.shields.io/github/stars/jyfu-vcl/CodecArena_public.svg?style=social&label=Star
[s138]: https://img.shields.io/github/stars/RobinY99/MR-IQA-2.svg?style=social&label=Star
[s139]: https://img.shields.io/github/stars/idealwhite/TDANet.svg?style=social&label=Star
[s140]: https://img.shields.io/github/stars/luckyhzt/unicolor.svg?style=social&label=Star
[s141]: https://img.shields.io/github/stars/ZerunLiu/Text-Guided-Mask-Free-Local-Image-Retouching.svg?style=social&label=Star
[s142]: https://img.shields.io/github/stars/yunpeng1998/TextIR.svg?style=social&label=Star
[s143]: https://img.shields.io/github/stars/ayaanzhaque/instruct-nerf2nerf.svg?style=social&label=Star
[s144]: https://img.shields.io/github/stars/changzheng123/L-CoIns.svg?style=social&label=Star
[s145]: https://img.shields.io/github/stars/submagr/RIC.svg?style=social&label=Star
[s146]: https://img.shields.io/github/stars/ysy31415/unipaint.svg?style=social&label=Star
[s147]: https://img.shields.io/github/stars/Picsart-AI-Research/HD-Painter.svg?style=social&label=Star
[s148]: https://img.shields.io/github/stars/xvjiarui/IMProv.svg?style=social&label=Star
[s149]: https://img.shields.io/github/stars/AWCXV/TextFusion.svg?style=social&label=Star
[s150]: https://img.shields.io/github/stars/sczhou/Upscale-A-Video.svg?style=social&label=Star
[s151]: https://img.shields.io/github/stars/Zhaozixiang1228/IF-FILM.svg?style=social&label=Star
[s152]: https://img.shields.io/github/stars/TencentARC/BrushNet.svg?style=social&label=Star
[s153]: https://img.shields.io/github/stars/zibojia/COCOCO.svg?style=social&label=Star
[s154]: https://img.shields.io/github/stars/ActiveVisionLab/gaussctrl.svg?style=social&label=Star
[s155]: https://img.shields.io/github/stars/skipper-zc/MMGInpainting.svg?style=social&label=Star
[s156]: https://img.shields.io/github/stars/quyp2000/XPSR.svg?style=social&label=Star
[s157]: https://img.shields.io/github/stars/Sealical/anywhere-multi-agent.svg?style=social&label=Star
[s158]: https://img.shields.io/github/stars/yimingz1218/DiffBody.svg?style=social&label=Star
[s159]: https://img.shields.io/github/stars/RotsteinNoam/Paint-by-Inpaint.svg?style=social&label=Star
[s160]: https://img.shields.io/github/stars/yeates/PromptFix.svg?style=social&label=Star
[s161]: https://img.shields.io/github/stars/puppy210/DaLPSR.svg?style=social&label=Star
[s162]: https://img.shields.io/github/stars/zyhrainbow/SSP-IR.svg?style=social&label=Star
[s163]: https://img.shields.io/github/stars/hwidong-kim/DAFT-GAN.svg?style=social&label=Star
[s164]: https://img.shields.io/github/stars/Nnn-s/CATdiffusion.svg?style=social&label=Star
[s165]: https://img.shields.io/github/stars/shallowdream204/DreamClear.svg?style=social&label=Star
[s166]: https://img.shields.io/github/stars/ZJU4EmbodiedAI/AnyEdit.svg?style=social&label=Star
[s167]: https://img.shields.io/github/stars/basiclab/FreeCond.svg?style=social&label=Star
[s168]: https://img.shields.io/github/stars/liyuantsao/HoliSDiP.svg?style=social&label=Star
[s169]: https://img.shields.io/github/stars/cilabuniba/i-dream-my-painting.svg?style=social&label=Star
[s170]: https://img.shields.io/github/stars/speedster01mct/Image-Regeneration.svg?style=social&label=Star
[s171]: https://img.shields.io/github/stars/TencentARC/BrushEdit.svg?style=social&label=Star
[s172]: https://img.shields.io/github/stars/hengliusky/CLIP-SR.svg?style=social&label=Star
[s173]: https://img.shields.io/github/stars/W-JG/RAP-SR.svg?style=social&label=Star
[s174]: https://img.shields.io/github/stars/SherryXTChen/Instruct-CLIP.svg?style=social&label=Star
[s175]: https://img.shields.io/github/stars/zhaolb4080/MTG-Fusion.svg?style=social&label=Star
[s176]: https://img.shields.io/github/stars/Zi-YuanYang/SCAN-PhysFed.svg?style=social&label=Star
[s177]: https://img.shields.io/github/stars/Zirconium233/DTPF.svg?style=social&label=Star
[s178]: https://img.shields.io/github/stars/LL3RD/DreamFuse-Code.svg?style=social&label=Star
[s179]: https://img.shields.io/github/stars/kongdehong/DPIR.svg?style=social&label=Star
[s180]: https://img.shields.io/github/stars/River-Zhang/ICEdit.svg?style=social&label=Star
[s181]: https://img.shields.io/github/stars/Andrew0613/Lumina-Omnilv.svg?style=social&label=Star
[s182]: https://img.shields.io/github/stars/cvlab-kaist/TAIR.svg?style=social&label=Star
[s183]: https://img.shields.io/github/stars/sunxiaoran01/VLM-IMI.svg?style=social&label=Star
[s184]: https://img.shields.io/github/stars/VCMHE/TGAF.svg?style=social&label=Star
[s185]: https://img.shields.io/github/stars/wangsen99/GEFU.svg?style=social&label=Star
[s186]: https://img.shields.io/github/stars/Feecuin/AWM-Fuse.svg?style=social&label=Star
[s187]: https://img.shields.io/github/stars/SijuMa2003/RIS-FUSION.svg?style=social&label=Star
[s188]: https://img.shields.io/github/stars/longtaojiang/Token-Painter.svg?style=social&label=Star
[s189]: https://img.shields.io/github/stars/KAIST-AILab/VL-DNP.svg?style=social&label=Star
[s190]: https://img.shields.io/github/stars/yiiizuo/Edit-Your-Interest.svg?style=social&label=Star
[s191]: https://img.shields.io/github/stars/nupurkmr9/npedit.svg?style=social&label=Star
[s192]: https://img.shields.io/github/stars/htyjers/NTN-Diff.svg?style=social&label=Star
[s193]: https://img.shields.io/github/stars/XinyuanHu66/SRSplat_Code.svg?style=social&label=Star
[s194]: https://img.shields.io/github/stars/ixilai/UP-Fusion.svg?style=social&label=Star
[s195]: https://img.shields.io/github/stars/WentaoLi-CV/TSANet.svg?style=social&label=Star
[s196]: https://img.shields.io/github/stars/weichow23/EditMGT.svg?style=social&label=Star
[s197]: https://img.shields.io/github/stars/CharlesGong12/FreeInpaint.svg?style=social&label=Star
[s198]: https://img.shields.io/github/stars/Liuxinyv/ReViSE.svg?style=social&label=Star
[s199]: https://img.shields.io/github/stars/Henry-Lee-real/DiTFuse.svg?style=social&label=Star
[s200]: https://img.shields.io/github/stars/cvlab-kaist/UniT.svg?style=social&label=Star
[s201]: https://img.shields.io/github/stars/hanna-xu/Diff-MEF.svg?style=social&label=Star
[s202]: https://img.shields.io/github/stars/JL6666JL/DTPSR.svg?style=social&label=Star
[s203]: https://img.shields.io/github/stars/oTvTog/QUSR.svg?style=social&label=Star
[s204]: https://img.shields.io/github/stars/yc-cui/LLaRS.svg?style=social&label=Star
[s205]: https://img.shields.io/github/stars/plbbl/GenSmoke-GS.svg?style=social&label=Star
[s206]: https://img.shields.io/github/stars/KlingAIResearch/ATR.svg?style=social&label=Star
[s207]: https://img.shields.io/github/stars/suweijian1996/DPOFusion.svg?style=social&label=Star
[s208]: https://img.shields.io/github/stars/PolyU-VCLab/GGT-100K.svg?style=social&label=Star
[s209]: https://img.shields.io/github/stars/batuhanntosun/RG-FVR.svg?style=social&label=Star
[s210]: https://img.shields.io/github/stars/Shaoyun2023/TEDFusion.svg?style=social&label=Star
[s211]: https://img.shields.io/github/stars/xin1u/OminiVR.svg?style=social&label=Star
[s212]: https://img.shields.io/github/stars/DragonisCV/EyeControl.svg?style=social&label=Star
[s213]: https://img.shields.io/github/stars/jasonleex1995/TAISR_needs_Reasoning.svg?style=social&label=Star
[s214]: https://img.shields.io/github/stars/SamsungLabs/HalluciText.svg?style=social&label=Star
[s215]: https://img.shields.io/github/stars/yz-wang/M2Restore.svg?style=social&label=Star
[s216]: https://img.shields.io/github/stars/Fediory/HVI-CIDNet.svg?style=social&label=Star
[s217]: https://img.shields.io/github/stars/hao1635/LangMamba.svg?style=social&label=Star
[s218]: https://img.shields.io/github/stars/liuyunjing0306/CINet.svg?style=social&label=Star
[s219]: https://img.shields.io/github/stars/doudou845133/MdaIF.svg?style=social&label=Star
[s220]: https://img.shields.io/github/stars/House-yuyu/ClearAIR.svg?style=social&label=Star
[s221]: https://img.shields.io/github/stars/zhangxulu1996/OmniColor.svg?style=social&label=Star
[s222]: https://img.shields.io/github/stars/otanl/dreamlite-stream.svg?style=social&label=Star
[s223]: https://img.shields.io/github/stars/RedRoman/Omni-H3.svg?style=social&label=Star
[s224]: https://img.shields.io/github/stars/abyildirim/inst-inpaint.svg?style=social&label=Star
[s225]: https://img.shields.io/github/stars/IVRL/InNeRF360.svg?style=social&label=Star
[s226]: https://img.shields.io/github/stars/LLaVA-VL/LLaVA-Interactive-Demo.svg?style=social&label=Star
[s227]: https://img.shields.io/github/stars/Troivyn/HazeCLIP.svg?style=social&label=Star
[s228]: https://img.shields.io/github/stars/Leiii-Cao/Text-DiFuse.svg?style=social&label=Star
[s229]: https://img.shields.io/github/stars/shuaizhengliu/InstructRestore.svg?style=social&label=Star
[s230]: https://img.shields.io/github/stars/HaoZhang1018/OmniFuse.svg?style=social&label=Star
[s231]: https://img.shields.io/github/stars/Auroral703/PerTouch.svg?style=social&label=Star
[s232]: https://img.shields.io/github/stars/TainanKyle/REORM.svg?style=social&label=Star
[s233]: https://img.shields.io/github/stars/HeyufeiAnto/Confusion.svg?style=social&label=Star
[s234]: https://img.shields.io/github/stars/gy65896/OneRestore.svg?style=social&label=Star
[s235]: https://img.shields.io/github/stars/Linfeng-Tang/ControlFusion.svg?style=social&label=Star
[s236]: https://img.shields.io/github/stars/wangzrk/LMHaze.svg?style=social&label=Star
[s237]: https://img.shields.io/github/stars/taco-group/4KAgent.svg?style=social&label=Star
[s238]: https://img.shields.io/github/stars/wyhlaowang/AutoFuse.svg?style=social&label=Star
[s239]: https://img.shields.io/github/stars/PolyU-VCLab/HarnessIR.svg?style=social&label=Star
[s240]: https://img.shields.io/github/stars/ChenDoubleJ/V2VFusion.svg?style=social&label=Star
[s241]: https://img.shields.io/github/stars/XunpengYi/Text-IF.svg?style=social&label=Star
[s242]: https://img.shields.io/github/stars/HaoZhang1018/RFC.svg?style=social&label=Star
[s243]: https://img.shields.io/github/stars/Lmmh058/VGDCFusion.svg?style=social&label=Star
[s244]: https://img.shields.io/github/stars/tvaranka/ZSVD.svg?style=social&label=Star
[s245]: https://img.shields.io/github/stars/gluucose/UniMedIR.svg?style=social&label=Star
[s246]: https://img.shields.io/github/stars/OpenImagingLab/InstantRetouch.svg?style=social&label=Star
[s247]: https://img.shields.io/github/stars/wqmaker/DiffCVE.svg?style=social&label=Star
[s248]: https://img.shields.io/github/stars/ZhehuiWu/SHARP.svg?style=social&label=Star
[s249]: https://img.shields.io/github/stars/Q-Future/Q-Bench.svg?style=social&label=Star
[s250]: https://img.shields.io/github/stars/TIGER-AI-Lab/EditReward.svg?style=social&label=Star
[s251]: https://img.shields.io/github/stars/mllmasajudge-anonymous/MLLM-as-a-Judge.svg?style=social&label=Star
[s252]: https://img.shields.io/github/stars/ChonghuinanWang/CREval.svg?style=social&label=Star
[s253]: https://img.shields.io/github/stars/ThEnded32/VLM4FIQA.svg?style=social&label=Star
[s254]: https://img.shields.io/github/stars/dhryougit/Hallucination-Assessment.svg?style=social&label=Star
[s255]: https://img.shields.io/github/stars/allenai/satlas-super-resolution.svg?style=social&label=Star
[s256]: https://img.shields.io/github/stars/wyhlaowang/LDFusion.svg?style=social&label=Star
[s257]: https://img.shields.io/github/stars/ChenzhaoNju/CCLGAN.svg?style=social&label=Star
[s258]: https://img.shields.io/github/stars/apple-aiml-research/pico-banana-400k.svg?style=social&label=Star
[s259]: https://img.shields.io/github/stars/shenytzzz/Follow-Your-Preference.svg?style=social&label=Star
[s260]: https://img.shields.io/github/stars/vivo/BluePixel.svg?style=social&label=Star
[s261]: https://img.shields.io/github/stars/kingnobro/Chat2SVG.svg?style=social&label=Star
[s262]: https://img.shields.io/github/stars/HerzogFL/VisPainter.svg?style=social&label=Star
[s263]: https://img.shields.io/github/stars/drdecurto/LLMforge.svg?style=social&label=Star
[s264]: https://img.shields.io/github/stars/itu-biai/measure-before-you-repair.svg?style=social&label=Star
[s265]: https://img.shields.io/github/stars/agenticCADedit/agenticCADedit.svg?style=social&label=Star
[s266]: https://img.shields.io/github/stars/kulibinai/cadfather.svg?style=social&label=Star
[s267]: https://img.shields.io/github/stars/lyf1212/LightHarness_Code.svg?style=social&label=Star
[s268]: https://img.shields.io/github/stars/NJU3DV-HumanoidGroup/CoAgent3D.svg?style=social&label=Star
[s269]: https://img.shields.io/github/stars/adamcwan/mathes.svg?style=social&label=Star
[s270]: https://img.shields.io/github/stars/CompVis/taming-transformers.svg?style=social&label=Star
[s271]: https://img.shields.io/github/stars/yeates/MMT.svg?style=social&label=Star
[s272]: https://img.shields.io/github/stars/Zj-BinXia/DiffIR.svg?style=social&label=Star
[s273]: https://img.shields.io/github/stars/Zancelot/Real-MFF.svg?style=social&label=Star
[s274]: https://img.shields.io/github/stars/hanna-xu/U2Fusion.svg?style=social&label=Star
[s275]: https://img.shields.io/github/stars/Linfeng-Tang/PIAFusion.svg?style=social&label=Star
[s276]: https://img.shields.io/github/stars/JinyuanLiu-CV/TarDAL.svg?style=social&label=Star
[s277]: https://img.shields.io/github/stars/wdhudiekou/UMF-CMGR.svg?style=social&label=Star
[s278]: https://img.shields.io/github/stars/dlut-dimt/ReCoNet.svg?style=social&label=Star
[s279]: https://img.shields.io/github/stars/Zhaozixiang1228/MMIF-CDDFuse.svg?style=social&label=Star
[s280]: https://img.shields.io/github/stars/Zhaozixiang1228/MMIF-DDFM.svg?style=social&label=Star
[s281]: https://img.shields.io/github/stars/wdzhao123/MetaFusion.svg?style=social&label=Star
[s282]: https://img.shields.io/github/stars/hanna-xu/MURF.svg?style=social&label=Star
[s283]: https://img.shields.io/github/stars/XunpengYi/Diff-IF.svg?style=social&label=Star
[s284]: https://img.shields.io/github/stars/jleuschn/lodopab_tech_ref.svg?style=social&label=Star
[s285]: https://img.shields.io/github/stars/sarahESL/PubMedCLIP.svg?style=social&label=Star
[s286]: https://img.shields.io/github/stars/microsoft/hi-ml.svg?style=social&label=Star
[s287]: https://img.shields.io/github/stars/Vision-CAIR/MiniGPT-Med.svg?style=social&label=Star
[s288]: https://img.shields.io/github/stars/TAU-VAILab/Lang3D-XL.svg?style=social&label=Star
[s289]: https://img.shields.io/github/stars/Zhong-Chenchen/SenseBench.svg?style=social&label=Star
[s290]: https://img.shields.io/github/stars/jbhuang0604/SelfExSR.svg?style=social&label=Star
[s291]: https://img.shields.io/github/stars/woozzu/ccnoise.svg?style=social&label=Star
[s292]: https://img.shields.io/github/stars/ZhangXinNan/RainDetectionAndRemoval.svg?style=social&label=Star
[s293]: https://img.shields.io/github/stars/SeungjunNah/DeepDeblur_release.svg?style=social&label=Star
[s294]: https://img.shields.io/github/stars/hezhangsprinter/ID-CGAN.svg?style=social&label=Star
[s295]: https://img.shields.io/github/stars/tkarras/progressive_growing_of_gans.svg?style=social&label=Star
[s296]: https://img.shields.io/github/stars/rui1996/DeRaindrop.svg?style=social&label=Star
[s297]: https://img.shields.io/github/stars/richzhang/PerceptualSimilarity.svg?style=social&label=Star
[s298]: https://img.shields.io/github/stars/csjunxu/PolyU-Real-World-Noisy-Images-Dataset.svg?style=social&label=Star
[s299]: https://img.shields.io/github/stars/weichen582/RetinexNet.svg?style=social&label=Star
[s300]: https://img.shields.io/github/stars/liruoteng/HeavyRainRemoval.svg?style=social&label=Star
[s301]: https://img.shields.io/github/stars/csjcai/RealSR.svg?style=social&label=Star
[s302]: https://img.shields.io/github/stars/joanshen0508/HA_deblur.svg?style=social&label=Star
[s303]: https://img.shields.io/github/stars/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution.svg?style=social&label=Star
[s304]: https://img.shields.io/github/stars/rimchang/RealBlur.svg?style=social&label=Star
[s305]: https://img.shields.io/github/stars/flyywh/SGM-Low-Light.svg?style=social&label=Star
[s306]: https://img.shields.io/github/stars/liuye123321/DMT-Net.svg?style=social&label=Star
[s307]: https://img.shields.io/github/stars/UCLA-VMG/GT-RAIN.svg?style=social&label=Star
[s308]: https://img.shields.io/github/stars/facebookresearch/segment-anything.svg?style=social&label=Star
[s309]: https://img.shields.io/github/stars/Sage-PhysicalAI/EmbodiedScan.svg?style=social&label=Star
[s310]: https://img.shields.io/github/stars/FreedomIntelligence/HuatuoGPT-Vision.svg?style=social&label=Star
[s311]: https://img.shields.io/github/stars/hyc2026/StoryTeller.svg?style=social&label=Star
[s312]: https://img.shields.io/github/stars/apple-aiml-research/ml-gie-bench.svg?style=social&label=Star
[s313]: https://img.shields.io/github/stars/hwanyu112/VIBE-Benchmark.svg?style=social&label=Star
[s314]: https://img.shields.io/github/stars/narthchin/RAIM-PIQA.svg?style=social&label=Star
[s315]: https://img.shields.io/github/stars/bioinf-jku/TTUR.svg?style=social&label=Star
[s316]: https://img.shields.io/github/stars/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts.svg?style=social&label=Star
