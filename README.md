<a id="top"></a>

<h1 align="center">Awesome Vision-Language Models in Low-Level Vision</h1>

<p align="center">Image restoration, enhancement and reconstruction with VLMs and multimodal large language models (MLLMs)</p>

<p align="center">
  <img src="https://awesome.re/badge.svg" alt="Awesome"> &nbsp;
  <b>861 distinct works</b> &nbsp; · &nbsp; 450 with code &nbsp; · &nbsp; 20 dataset resources &nbsp; · &nbsp; 17 Dec 2026
</p>

## Browse the collection

| Perspective | Explore |
|:--|:--|
| **[Adaptation](#adaptation)** | [Visual side](#visual) · [Language side](#language) · [Efficient tuning and alignment](#efficient) |
| **[Auxiliary roles](#auxiliary)** | [Semantic Provider](#semantics) · [Degradation Interpreter](#degradation) · [Quality Evaluator](#quality) · [Intelligent Controller](#controller) |
| **[Restoration](#restorer)** | [Discrete tokens](#tokens) · [Continuous features](#features) · [Vector paths](#paths) · [Tokenizers](#tokenizers) |
| **[Tasks and domains](#tasks)** | [Inpainting](#inpainting) · [Fusion](#fusion) · [Medical imaging](#medical) · [Remote sensing, video and 3D](#domains) |
| **[Data and evaluation](#resources)** | [Dataset directory](#datasets) · [Dataset papers](#data-papers) · [Benchmarks](#benchmarks) · [Metrics](#metrics) |
| **[Further reading](#reading)** | [Surveys](#surveys) · [Foundations](#foundations) · [Baselines](#baselines) · [Extensions](#extensions) · [Related work](#other) |

**Who reconstructs the output?** If a separate model restores the image, start with [auxiliary roles](#auxiliary). If the backbone predicts the output tokens, features or paths, start with [VLM as Restorer](#restorer). Each work counts once, even when it appears under several headings.

<details>
<summary><b>How to read the tables</b></summary>

- **Venue** identifies the published version when available. Acceptance announcements and withdrawn submissions are marked. When available, a linked venue opens the official record or program alongside an accessible copy or bibliographic entry.
- **Date** is the earliest documented public month, including a preprint or public conference presentation. An asterisk marks a month estimated from bibliographic records. Lists run newest first.
- **Code** distinguishes implementations from project pages, data and weights. A dash means no public resource was confirmed. A star count refers to the linked repository and appears once per work.
- **†** marks supporting work and **‡** marks a related extension. The *secondary* label identifies additional roles specified in the survey’s method tables. A *restorer* in an auxiliary list also predicts the output representation. A *baseline* appears for comparison.

To suggest a correction or a paper, [open an issue](https://github.com/ChunmingHe/awesome-multimodal-large-language-models-in-low-level-vision/issues/new) with the paper link and the relevant method section.

</details>

<a id="adaptation"></a>

## 1 Adapting VLMs for Low-Level Vision

Which component is trained, and how does it handle low-level visual detail?

[Visual side](#visual) · [Language side](#language) · [Efficient tuning and alignment](#efficient)

<a id="visual"></a>

### 1.1 Visual side

[Resolution handling](#resolution) · [Degradation-aware encoders](#encoders)

<a id="resolution"></a>

#### 1.1.1 Resolution handling · 29

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**HIFC-IQA: Train-Free Cross-Domain Image Quality Assessment via Dual-Process Cognition**](https://neurips.cc/virtual/2026/poster/149761) † | NeurIPS | 2026-11 | [GitHub](https://github.com/Hitly3015/HIFC-IQA)<br>![Stars](https://img.shields.io/github/stars/Hitly3015/HIFC-IQA.svg?style=social&label=Star) |
| [**ResVision: Spectrum-Matched Resizing and Context-Preserving Inspection for VLMs**](https://arxiv.org/abs/2611.26318) † | arXiv | 2026-11 | — |
| [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) † | arXiv | 2026-08 | [GitHub](https://github.com/jzhws/LLaVA-Assessor)<br>![Stars](https://img.shields.io/github/stars/jzhws/LLaVA-Assessor.svg?style=social&label=Star) |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://arxiv.org/abs/2608.14543) | [ECCV WS (LoViF)](https://openreview.net/forum?id=U8oZPCQSm3) | 2026-08 | — |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) † | ICML | 2026-07 | — |
| [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://arxiv.org/abs/2607.27898) | [ISPRS JPRS](https://doi.org/10.1016/j.isprsjprs.2026.07.028) | 2026-07 | [GitHub](https://github.com/zzaiyan/CoRE-UIR)<br>![Stars](https://img.shields.io/github/stars/zzaiyan/CoRE-UIR.svg?style=social&label=Star) |
| [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://arxiv.org/abs/2606.16799) † | [ICME](https://doi.org/10.1109/ICME66108.2026.11790760) | 2026-06 | [GitHub](https://github.com/YMlinfeng/MST-CLIPIQA)<br>![Stars](https://img.shields.io/github/stars/YMlinfeng/MST-CLIPIQA.svg?style=social&label=Star) |
| [**Learning Where to Look and How to Judge: Resolution-agnostic Image Quality Assessment with Quality-aware Saliency**](https://openaccess.thecvf.com/content/CVPR2026/html/Gedik_Learning_Where_to_Look_and_How_to_Judge_Resolution-agnostic_Image_CVPR_2026_paper.html) † | CVPR | 2026-06 | [GitHub](https://github.com/hakan-emre-gedik/ReLIQS)<br>![Stars](https://img.shields.io/github/stars/hakan-emre-gedik/ReLIQS.svg?style=social&label=Star) |
| [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) † | NeurIPS | 2026-06 | [GitHub](https://github.com/narthchin/Tool-IQA)<br>![Stars](https://img.shields.io/github/stars/narthchin/Tool-IQA.svg?style=social&label=Star) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) † | AAAI 2027 (accepted) | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**Global-Local Dual Perception for MLLMs in High-Resolution Text-Rich Image Translation**](https://eccv.ecva.net/virtual/2026/poster/5236) † | ECCV | 2026-02 | [Project](https://github.com/JunxinLu001/GLoTran) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) † | NeurIPS | 2026-01 | — |
| [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://arxiv.org/abs/2601.02918) † | [ECCV](https://doi.org/10.1007/978-3-032-37026-6_34) | 2026-01 | [GitHub](https://github.com/EthanLiang99/Zoom-IQA)<br>![Stars](https://img.shields.io/github/stars/EthanLiang99/Zoom-IQA.svg?style=social&label=Star) |
| [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) | ICCV | 2025-10 | [GitHub](https://github.com/Roveer/Patch-Based-Adapter)<br>![Stars](https://img.shields.io/github/stars/Roveer/Patch-Based-Adapter.svg?style=social&label=Star) |
| [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) † | ICLR | 2025-09 | [GitHub](https://github.com/TianyuCodings/EdiVal)<br>![Stars](https://img.shields.io/github/stars/TianyuCodings/EdiVal.svg?style=social&label=Star) |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://arxiv.org/abs/2504.11733) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3657415) | 2025-04 | — |
| [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://arxiv.org/abs/2502.01707) † | [ISCAS](https://doi.org/10.1109/ISCAS56072.2025.11043366) | 2025-02 | [GitHub](https://github.com/JunFu1995/CLIP-DQA)<br>![Stars](https://img.shields.io/github/stars/JunFu1995/CLIP-DQA.svg?style=social&label=Star) |
| [**FeatSharp: Your Vision Model Features, Sharper**](https://icml.cc/virtual/2025/poster/44186) † | ICML | 2025-02 | [GitHub](https://github.com/NVlabs/FeatSharp)<br>![Stars](https://img.shields.io/github/stars/NVlabs/FeatSharp.svg?style=social&label=Star) |
| [**Low-Light Image Enhancement via Generative Perceptual Priors**](https://arxiv.org/abs/2412.20916) · GPP-LLIE | [AAAI](https://doi.org/10.1609/aaai.v39i10.33168) | 2024-12 | [GitHub](https://github.com/LowLevelAI/GPP-LLIE)<br>![Stars](https://img.shields.io/github/stars/LowLevelAI/GPP-LLIE.svg?style=social&label=Star) |
| [**NVILA: Efficient Frontier Visual Language Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_NVILA_Efficient_Frontier_Visual_Language_Models_CVPR_2025_paper.html) † | CVPR | 2024-12 | [GitHub](https://github.com/NVlabs/VILA)<br>![Stars](https://img.shields.io/github/stars/NVlabs/VILA.svg?style=social&label=Star) |
| [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) | ICLR | 2024-12 | [GitHub](https://github.com/mrluin/UniRestorer)<br>![Stars](https://img.shields.io/github/stars/mrluin/UniRestorer.svg?style=social&label=Star) |
| [**Enhancing Ultrahigh Resolution Remote Sensing Imagery Analysis With ImageRAG: A new framework**](https://arxiv.org/abs/2411.07688) † | [GRSM](https://doi.org/10.1109/mgrs.2025.3574742) | 2024-11 | [GitHub](https://github.com/om-ai-lab/ImageRAG)<br>![Stars](https://img.shields.io/github/stars/om-ai-lab/ImageRAG.svg?style=social&label=Star) |
| [**Dog-IQA: Standard-guided Zero-shot MLLM for Mix-grained Image Quality Assessment**](https://arxiv.org/abs/2410.02505) † | arXiv | 2024-10 | [Project](https://github.com/Kai-Liu001/Dog-IQA) |
| [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) | arXiv | 2024-10 | [GitHub](https://github.com/shallowdream204/LoRA-IR)<br>![Stars](https://img.shields.io/github/stars/shallowdream204/LoRA-IR.svg?style=social&label=Star) |
| [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://arxiv.org/abs/2405.18842) † | [TIP](https://doi.org/10.1109/tip.2025.3639998) | 2024-05 | [GitHub](https://github.com/XPixelGroup/DepictQA)<br>![Stars](https://img.shields.io/github/stars/XPixelGroup/DepictQA.svg?style=social&label=Star) |
| [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) † | arXiv | 2024-03 | [GitHub](https://github.com/miccunifi/QualiCLIP)<br>![Stars](https://img.shields.io/github/stars/miccunifi/QualiCLIP.svg?style=social&label=Star) |
| [**LLaVA-NeXT: Improved reasoning, OCR, and world knowledge**](https://llava-vl.github.io/blog/2024-01-30-llava-next/) † | Blog | 2024-01 | [GitHub](https://github.com/haotian-liu/LLaVA)<br>![Stars](https://img.shields.io/github/stars/haotian-liu/LLaVA.svg?style=social&label=Star) |
| [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) † | CVPR | 2023-03 | [GitHub](https://github.com/zwx8981/LIQE)<br>![Stars](https://img.shields.io/github/stars/zwx8981/LIQE.svg?style=social&label=Star) |
| [**Exploring CLIP for Assessing the Look and Feel of Images**](https://arxiv.org/abs/2207.12396) † | [AAAI](https://doi.org/10.1609/aaai.v37i2.25353) | 2022-07 | [GitHub](https://github.com/IceClear/CLIP-IQA)<br>![Stars](https://img.shields.io/github/stars/IceClear/CLIP-IQA.svg?style=social&label=Star) |

[↑ Browse](#top)

<a id="encoders"></a>

#### 1.1.2 Degradation-aware encoders · 20

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) | arXiv | 2026-08 | — |
| [**LEIQ-Assessor: Multi-dimensional Quality Assessment of Low-light Enhanced Images via Multi-task Learning**](https://arxiv.org/abs/2606.29752) † | [QoMEX](https://doi.org/10.1109/qomex69967.2026.11618385) | 2026-06 | [GitHub](https://github.com/sunwei925/LEIQ-Assessor)<br>![Stars](https://img.shields.io/github/stars/sunwei925/LEIQ-Assessor.svg?style=social&label=Star) |
| [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://arxiv.org/abs/2602.23890) | [TIP](https://doi.org/10.1109/tip.2026.3671639) | 2026-02 | [GitHub](https://github.com/nathan66666/DACESR)<br>![Stars](https://img.shields.io/github/stars/nathan66666/DACESR.svg?style=social&label=Star) |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| [**Learning Ordinal Degradation Representations with Textual Priors for Diffusion-Based Blind Image Super-Resolution**](https://arxiv.org/abs/2512.10340) | arXiv | 2025-12 | [Project](https://shyandram.dev/projects/diffusion-sr.html) |
| [**Vision-Language Model Guided Image Restoration**](https://arxiv.org/abs/2512.17292) | [IVC](https://doi.org/10.1016/j.imavis.2026.106091) | 2025-12 | — |
| [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) | Scientific Reports | 2025-11 | [Data](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://arxiv.org/abs/2508.14475) † | [AAAI](https://doi.org/10.1609/aaai.v40i11.37846) | 2025-08 | [GitHub](https://github.com/sxfly99/FGResQ)<br>![Stars](https://img.shields.io/github/stars/sxfly99/FGResQ.svg?style=social&label=Star) |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) | Scientific Reports | 2025-08 | — |
| [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) · VLU-Net | CVPR | 2025-03 | [GitHub](https://github.com/xianggkl/VLU-Net)<br>![Stars](https://img.shields.io/github/stars/xianggkl/VLU-Net.svg?style=social&label=Star) |
| [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) | ICLR | 2024-12 | [GitHub](https://github.com/mrluin/UniRestorer) |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://arxiv.org/abs/2411.07445) | [TMM](https://doi.org/10.1109/tmm.2025.3535316) | 2024-11 | — |
| [**Leveraging vision-language prompts for real-world image restoration and enhancement**](https://openalex.org/works/W4404436689) | [CVIU](https://doi.org/10.1016/j.cviu.2024.104222) | 2024-11* | — |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://arxiv.org/abs/2408.14342) | [TRPMS](https://doi.org/10.1109/trpms.2025.3628646) | 2024-08 | — |
| [**Photo-Realistic Image Restoration in the Wild with Controlled Vision-Language Models**](https://arxiv.org/abs/2404.09732) | [CVPRW](https://doi.org/10.1109/cvprw63382.2024.00658) | 2024-04 | [GitHub](https://github.com/Algolzw/daclip-uir)<br>![Stars](https://img.shields.io/github/stars/Algolzw/daclip-uir.svg?style=social&label=Star) |
| [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) † | arXiv | 2024-03 | [GitHub](https://github.com/miccunifi/QualiCLIP) |
| [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/cswry/SeeSR)<br>![Stars](https://img.shields.io/github/stars/cswry/SeeSR.svg?style=social&label=Star) |
| [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) | ECCV | 2023-10 | [GitHub](https://github.com/jiangyitong/AutoDIR)<br>![Stars](https://img.shields.io/github/stars/jiangyitong/AutoDIR.svg?style=social&label=Star) |
| [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) · DA-CLIP | ICLR | 2023-10 | [GitHub](https://github.com/Algolzw/daclip-uir)<br>![Stars](https://img.shields.io/github/stars/Algolzw/daclip-uir.svg?style=social&label=Star) |
| [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) † | CVPR | 2023-03 | [GitHub](https://github.com/zwx8981/LIQE) |

[↑ Browse](#top)

<a id="language"></a>

### 1.2 Language side

[Soft prompts](#prompts) · [Instruction tuning](#instruction)

<a id="prompts"></a>

#### 1.2.1 Soft prompts · 36

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Make blind image quality assessment versatile via learning text-general prompts and dataset-specific prototypes**](https://arxiv.org/abs/2612.22295) † | arXiv | 2026-12 | — |
| [**UBLLIE: Unified Backlight and Low-Light Image Enhancement**](https://arxiv.org/abs/2608.04429) | arXiv | 2026-08 | [Project](https://github.com/Yassmin-Yassin/UBLLIE) |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) | arXiv | 2026-08 | — |
| [**Simon-SR: Spatially Adaptive Modulation and Visual Prompt Adaptation for Text-Reinforced Super-Resolution**](https://arxiv.org/abs/2607.09351) | arXiv | 2026-07 | [GitHub](https://github.com/CHT05017/ICAIS26-SimonSR)<br>![Stars](https://img.shields.io/github/stars/CHT05017/ICAIS26-SimonSR.svg?style=social&label=Star) |
| [**Leveraging Text-Modulated Semantic Guidance for Low-Light Endoscopic Image Enhancement**](https://openalex.org/works/W7161710849) | [TMI](https://doi.org/10.1109/tmi.2026.3694909) | 2026-05* | — |
| [**Generalizable Face Forgery Detection via Separable Prompt Learning**](https://arxiv.org/abs/2604.17307) † | arXiv | 2026-04 | [GitHub](https://github.com/OUC-YER/SePL-DeepfakeDetection)<br>![Stars](https://img.shields.io/github/stars/OUC-YER/SePL-DeepfakeDetection.svg?style=social&label=Star) |
| [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) † | CVPR | 2026-02 | [GitHub](https://github.com/FluoCLIP/FluoCLIP)<br>![Stars](https://img.shields.io/github/stars/FluoCLIP/FluoCLIP.svg?style=social&label=Star) |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://arxiv.org/abs/2601.19129) | [ICASSP](https://doi.org/10.1109/ICASSP55912.2026.11462118) | 2026-01 | — |
| [**S3-CLIP: Video Super Resolution for Person-ReID**](https://arxiv.org/abs/2601.08807) | [WACVW](https://doi.org/10.1109/wacvw68408.2026.00174) | 2026-01 | [GitHub](https://github.com/TomasDelaney/S3-CLIP)<br>![Stars](https://img.shields.io/github/stars/TomasDelaney/S3-CLIP.svg?style=social&label=Star) |
| [**Causality-guided Prompt Learning for Vision-language Models via Visual Granulation**](https://openaccess.thecvf.com/content/ICCV2025/html/Gao_Causality-guided_Prompt_Learning_for_Vision-language_Models_via_Visual_Granulation_ICCV_2025_paper.html) † | ICCV | 2025-09 | [GitHub](https://github.com/GaoMY-521/causality-guided-prompt-learning)<br>![Stars](https://img.shields.io/github/stars/GaoMY-521/causality-guided-prompt-learning.svg?style=social&label=Star) |
| [**CLIP-DQA V2: Exploring CLIP for Dehazed Image Quality Assessment From a Fragment-Level Perspective**](https://openalex.org/works/W7083289874) † | [IEEE SPL](https://doi.org/10.1109/lsp.2025.3615082) | 2025-09* | — |
| [**Parameter-Efficient Adaptation of mPLUG-Owl2 via Pixel-Level Visual Prompts for NR-IQA**](https://arxiv.org/abs/2509.03494) † | arXiv | 2025-09 | [GitHub](https://github.com/yahya-ben/mplug2-vp-for-nriqa)<br>![Stars](https://img.shields.io/github/stars/yahya-ben/mplug2-vp-for-nriqa.svg?style=social&label=Star) |
| [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) † | ICML | 2025-08 | [GitHub](https://github.com/xiao-mi-d/Q-CLIP)<br>![Stars](https://img.shields.io/github/stars/xiao-mi-d/Q-CLIP.svg?style=social&label=Star) |
| [**TextMEF: Text-guided Prompt Learning for Multi-exposure Image Fusion**](https://www.ijcai.org/proceedings/2025/175) | IJCAI | 2025-08 | — |
| [**When Schrödinger Bridge Meets Real-World Image Dehazing with Unpaired Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Lan_When_Schrodinger_Bridge_Meets_Real-World_Image_Dehazing_with_Unpaired_Training_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/ywxjm/DehazeSB)<br>![Stars](https://img.shields.io/github/stars/ywxjm/DehazeSB.svg?style=social&label=Star) |
| [**UDAN-CLIP: Diffusion attention network with contrastive language-image joint learning for underwater image enhancement**](https://arxiv.org/abs/2505.19895) | [PR](https://doi.org/10.1016/j.patcog.2026.113573) | 2025-05 | [GitHub](https://github.com/BRAIN-Lab-AI/UDAN-CLIP)<br>![Stars](https://img.shields.io/github/stars/BRAIN-Lab-AI/UDAN-CLIP.svg?style=social&label=Star) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) | CVPR | 2025-04 | — |
| [**Controlling vision-language model for enhancing image restoration**](https://openalex.org/works/W4409252419) | [IVC](https://doi.org/10.1016/j.imavis.2025.105538) | 2025-04* | — |
| [**DA2Diff: Exploring Degradation-aware Adaptive Diffusion Priors for All-in-One Weather Restoration**](https://arxiv.org/abs/2504.05135) | arXiv | 2025-04 | — |
| [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) | ICCV | 2025-03 | [GitHub](https://github.com/ZhehuiWu/MP-HSIR)<br>![Stars](https://img.shields.io/github/stars/ZhehuiWu/MP-HSIR.svg?style=social&label=Star) |
| [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://arxiv.org/abs/2502.01707) † | [ISCAS](https://doi.org/10.1109/ISCAS56072.2025.11043366) | 2025-02 | [GitHub](https://github.com/JunFu1995/CLIP-DQA) |
| [**Unveiling the Underwater World: CLIP Perception Model-Guided Underwater Image Enhancement**](https://arxiv.org/abs/2507.06234) | [PR](https://doi.org/10.1016/j.patcog.2025.111395) | 2025-01* | [GitHub](https://github.com/Ave001025/UIE_CLIP)<br>![Stars](https://img.shields.io/github/stars/Ave001025/UIE_CLIP.svg?style=social&label=Star) |
| [**Adaptive Fuzzy Degradation Perception Based on CLIP Prior for All-in-One Image Restoration**](https://openalex.org/works/W4405269928) | [TFS](https://doi.org/10.1109/tfuzz.2024.3512864) | 2024-12 | [Project](https://github.com/jackliu63656/ADPforAIR) |
| [**Leveraging Content and Context Cues for Low-Light Image Enhancement**](https://arxiv.org/abs/2412.07693) | [TMM](https://doi.org/10.1109/tmm.2025.3543047) | 2024-12 | [GitHub](https://github.com/igor-morawski/tmm-sem)<br>![Stars](https://img.shields.io/github/stars/igor-morawski/tmm-sem.svg?style=social&label=Star) |
| [**Contourlet Residual for Prompt Learning Enhanced Infrared Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/391_ECCV_2024_paper.php) | ECCV | 2024-09 | [GitHub](https://github.com/hey-it-s-me/CoRPLE)<br>![Stars](https://img.shields.io/github/stars/hey-it-s-me/CoRPLE.svg?style=social&label=Star) |
| [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) · WResVLM | ECCV | 2024-09 | [GitHub](https://github.com/jiaqixuac/WResVLM)<br>![Stars](https://img.shields.io/github/stars/jiaqixuac/WResVLM.svg?style=social&label=Star) |
| [**CLIP-AGIQA: Boosting the Performance of AI-Generated Image Quality Assessment with CLIP**](https://arxiv.org/abs/2408.15098) † | [ICPR](https://doi.org/10.1007/978-3-031-78125-4_4) | 2024-08 | [GitHub](https://github.com/wzczc/CLIP-AGIQA)<br>![Stars](https://img.shields.io/github/stars/wzczc/CLIP-AGIQA.svg?style=social&label=Star) |
| [**Perceive-IR: Learning to Perceive Degradation Better for All-in-One Image Restoration**](https://arxiv.org/abs/2408.15994) | [TIP](https://doi.org/10.1109/tip.2025.3566300) | 2024-08 | [GitHub](https://github.com/House-yuyu/Perceive-IR)<br>![Stars](https://img.shields.io/github/stars/House-yuyu/Perceive-IR.svg?style=social&label=Star) |
| [**Underwater image enhancement by diffusion model with customized CLIP-classifier**](https://arxiv.org/abs/2405.16214) | [PR](https://doi.org/10.1016/j.patcog.2025.112232) | 2024-05 | [GitHub](https://github.com/OUCVisionGroup/CLIP-UIE)<br>![Stars](https://img.shields.io/github/stars/OUCVisionGroup/CLIP-UIE.svg?style=social&label=Star) |
| [**Unsupervised Image Prior via Prompt Learning and CLIP Semantic Guidance for Low-Light Image Enhancement**](https://arxiv.org/abs/2405.11478) | [CVPRW](https://doi.org/10.1109/cvprw63382.2024.00604) | 2024-05 | [Project](https://github.com/igor-morawski/NTIRE24) |
| [**RESTORE: Towards Feature Shift for Vision-Language Prompt Learning**](https://arxiv.org/abs/2403.06136) † | arXiv | 2024-03 | [GitHub](https://github.com/Yaphabates/RESTORE_)<br>![Stars](https://img.shields.io/github/stars/Yaphabates/RESTORE_.svg?style=social&label=Star) |
| [**Low-light Image Enhancement via CLIP-Fourier Guided Wavelet Diffusion**](https://arxiv.org/abs/2401.03788) · CFWD | [TOMM](https://doi.org/10.1145/3764933) | 2024-01 | [GitHub](https://github.com/hejh8/CFWD)<br>![Stars](https://img.shields.io/github/stars/hejh8/CFWD.svg?style=social&label=Star) |
| [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) | ECCV | 2023-12 | [GitHub](https://github.com/open-mmlab/PowerPaint)<br>![Stars](https://img.shields.io/github/stars/open-mmlab/PowerPaint.svg?style=social&label=Star) |
| [**CLIP Guided Image-perceptive Prompt Learning for Image Enhancement**](https://arxiv.org/abs/2311.03943) | arXiv | 2023-11 | — |
| [**Iterative Prompt Learning for Unsupervised Backlit Image Enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Liang_Iterative_Prompt_Learning_for_Unsupervised_Backlit_Image_Enhancement_ICCV_2023_paper.html) · CLIP-LIT | ICCV | 2023-03 | [GitHub](https://github.com/ZhexinLiang/CLIP-LIT)<br>![Stars](https://img.shields.io/github/stars/ZhexinLiang/CLIP-LIT.svg?style=social&label=Star) |
| [**Exploring CLIP for Assessing the Look and Feel of Images**](https://arxiv.org/abs/2207.12396) † | [AAAI](https://doi.org/10.1609/aaai.v37i2.25353) | 2022-07 | [GitHub](https://github.com/IceClear/CLIP-IQA) |

[↑ Browse](#top)

<a id="instruction"></a>

#### 1.2.2 Instruction tuning · 86

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) | arXiv | 2026-11 | — |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) | arXiv | 2026-11 | — |
| [**NightIQA: A Comprehensive Dataset and Benchmark for MLLM-Based Nighttime Image Quality Assessment**](https://arxiv.org/abs/2611.04811) † | WACV 2027 (accepted) | 2026-11 | — |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) | arXiv | 2026-11 | — |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) ‡ | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**AdaRetouch: An Interleaved Vision-Language Agent for Adaptive Multi-Turn Image Retouching**](https://aclanthology.org/2026.emnlp-main.1565/) | EMNLP | 2026-10 | — |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) | arXiv | 2026-10 | — |
| [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) | arXiv | 2026-10 | [GitHub](https://github.com/heli-qi/EORestore-Agent)<br>![Stars](https://img.shields.io/github/stars/heli-qi/EORestore-Agent.svg?style=social&label=Star) |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) ‡ | arXiv | 2026-10 | — |
| [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://arxiv.org/abs/2610.08698) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3835531) | 2026-10 | [GitHub](https://github.com/ggaojian/PrimitiveCAD)<br>![Stars](https://img.shields.io/github/stars/ggaojian/PrimitiveCAD.svg?style=social&label=Star) |
| [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) | arXiv | 2026-10 | [GitHub](https://github.com/CUHK-AIM-Group/UniField_plusplus)<br>![Stars](https://img.shields.io/github/stars/CUHK-AIM-Group/UniField_plusplus.svg?style=social&label=Star) |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) † | arXiv | 2026-10 | — |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://arxiv.org/abs/2609.24768) | [ACM MM](https://doi.org/10.1145/3767308.3835726) | 2026-09 | — |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) | arXiv | 2026-09 | — |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) † | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://arxiv.org/abs/2608.24020) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3836503) | 2026-08 | — |
| [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) † | arXiv | 2026-08 | [GitHub](https://github.com/jzhws/LLaVA-Assessor) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) † | arXiv | 2026-08 | — |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) ‡ | arXiv | 2026-07 | — |
| [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) † | ECCV | 2026-07 | [GitHub](https://github.com/zibuyu-02/IQA-T1)<br>![Stars](https://img.shields.io/github/stars/zibuyu-02/IQA-T1.svg?style=social&label=Star) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://arxiv.org/abs/2607.16742) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3716410) | 2026-07 | — |
| [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) ‡ | ASME IDETC/CIE | 2026-07 | [GitHub](https://github.com/AdityaJoglekar/Ortho2CAD)<br>![Stars](https://img.shields.io/github/stars/AdityaJoglekar/Ortho2CAD.svg?style=social&label=Star) |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) ‡ | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) | CVPR Findings | 2026-06 | [GitHub](https://github.com/OpenDFM/Image_Edit_Agent)<br>![Stars](https://img.shields.io/github/stars/OpenDFM/Image_Edit_Agent.svg?style=social&label=Star) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) ‡ | EMNLP | 2026-06 | — |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) ‡ | arXiv | 2026-06 | — |
| [**Unified Multimodal Autoregressive Modeling with Shared Context—Visual Tokenizer is Key to Unification**](https://icml.cc/virtual/2026/poster/62086) ‡ | ICML | 2026-06 | [GitHub](https://github.com/ShareLab-SII/UniAR)<br>![Stars](https://img.shields.io/github/stars/ShareLab-SII/UniAR.svg?style=social&label=Star) |
| [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) † | NeurIPS | 2026-06 | [GitHub](https://github.com/nianbai006/SDG)<br>![Stars](https://img.shields.io/github/stars/nianbai006/SDG.svg?style=social&label=Star) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) † | arXiv | 2026-05 | — |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) ‡ | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner)<br>![Stars](https://img.shields.io/github/stars/IntMeGroup/EditRefiner.svg?style=social&label=Star) |
| [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/NothingIknow/VLM-CC)<br>![Stars](https://img.shields.io/github/stars/NothingIknow/VLM-CC.svg?style=social&label=Star) |
| [**EditCaption: Human-Refined SFT and HAE-DPO for Image Editing Instruction Synthesis**](https://arxiv.org/abs/2604.08213) ‡ | arXiv | 2026-04 | — |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) † | arXiv | 2026-04 | — |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Zhang_Redefining_Quality_Criteria_and_Distance-Aware_Score_Modeling_for_Image_Editing_CVPRW_2026_paper.html) † | CVPRW | 2026-04 | — |
| [**RIRF: Reasoning Image Restoration Framework**](https://arxiv.org/abs/2604.09511) | arXiv | 2026-04 | — |
| [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) † | arXiv | 2026-04 | [GitHub](https://github.com/wesar1/UniEditBench)<br>![Stars](https://img.shields.io/github/stars/wesar1/UniEditBench.svg?style=social&label=Star) |
| [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://arxiv.org/abs/2604.27375) | [SIGGRAPH](https://doi.org/10.1145/3799902.3811065) | 2026-04 | [GitHub](https://github.com/OpenVeraTeam/VeraRetouch)<br>![Stars](https://img.shields.io/github/stars/OpenVeraTeam/VeraRetouch.svg?style=social&label=Star) |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) | arXiv | 2026-03 | — |
| [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) † | arXiv | 2026-03 | [GitHub](https://github.com/YuxuanJJ/Q-Tacit)<br>![Stars](https://img.shields.io/github/stars/YuxuanJJ/Q-Tacit.svg?style=social&label=Star) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) | ECCV | 2026-03 | — |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://arxiv.org/abs/2602.03558) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3734768) | 2026-02 | — |
| [**Global-Local Dual Perception for MLLMs in High-Resolution Text-Rich Image Translation**](https://eccv.ecva.net/virtual/2026/poster/5236) † | ECCV | 2026-02 | [Project](https://github.com/JunxinLu001/GLoTran) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) | arXiv | 2026-02 | — |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) † | NeurIPS | 2026-01 | — |
| [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://arxiv.org/abs/2601.02918) † | [ECCV](https://doi.org/10.1007/978-3-032-37026-6_34) | 2026-01 | [GitHub](https://github.com/EthanLiang99/Zoom-IQA) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://arxiv.org/abs/2512.06328) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i8.37544) | 2025-12 | — |
| [**Robust-R1: Degradation-Aware Reasoning for Robust Visual Understanding**](https://arxiv.org/abs/2512.17532) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i11.37902) | 2025-12 | [GitHub](https://github.com/jqtangust/Robust-R1)<br>![Stars](https://img.shields.io/github/stars/jqtangust/Robust-R1.svg?style=social&label=Star) |
| [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) | CVPR | 2025-12 | [Project](https://github.com/lwq20020127/UARE) |
| [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) ‡ | CVPR | 2025-11 | [GitHub](https://github.com/zhiyuanyou/PhotoFramer-Code)<br>![Stars](https://img.shields.io/github/stars/zhiyuanyou/PhotoFramer-Code.svg?style=social&label=Star) |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://arxiv.org/abs/2511.13478) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i6.42464) | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) | arXiv | 2025-11 | [GitHub](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs)<br>![Stars](https://img.shields.io/github/stars/ZhangHuixin1103/Task-Transfer-VICL-VLMs.svg?style=social&label=Star) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://arxiv.org/abs/2510.08157) ‡ | [ECCV](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) † | arXiv | 2025-09 | — |
| [**LaTo: Landmark-Tokenized Diffusion Transformer for Fine-Grained Human Face Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/074b0ec9ba8709ce2d14cd46ea7294e9-Abstract-Conference.html) ‡ | ICLR | 2025-09 | [GitHub](https://github.com/alibaba/landmark-tokenized-dit)<br>![Stars](https://img.shields.io/github/stars/alibaba/landmark-tokenized-dit.svg?style=social&label=Star) |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) | arXiv | 2025-08 | — |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) ‡ | NeurIPS | 2025-06 | — |
| [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) | NeurIPS | 2025-06 | [GitHub](https://github.com/LYL1015/JarvisArt)<br>![Stars](https://img.shields.io/github/stars/LYL1015/JarvisArt.svg?style=social&label=Star) |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1)<br>![Stars](https://img.shields.io/github/stars/Junboooo/RealSR-R1.svg?style=social&label=Star) |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) ‡ | arXiv | 2025-05 | — |
| [**MonetGPT: Solving Puzzles Enhances MLLMs' Image Retouching Skills**](https://arxiv.org/abs/2505.06176) | [TOG](https://doi.org/10.1145/3730926) | 2025-05 | [GitHub](https://github.com/niladridutt/monetGPT)<br>![Stars](https://img.shields.io/github/stars/niladridutt/monetGPT.svg?style=social&label=Star) |
| [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) † | ICCV | 2025-05 | [GitHub](https://github.com/aimagelab/DICE)<br>![Stars](https://img.shields.io/github/stars/aimagelab/DICE.svg?style=social&label=Star) |
| [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) | CVPR | 2025-04 | [GitHub](https://github.com/LYL1015/JarvisIR)<br>![Stars](https://img.shields.io/github/stars/LYL1015/JarvisIR.svg?style=social&label=Star) |
| [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) † | arXiv | 2025-04 | [GitHub](https://github.com/yeppp27/Q-Adapt)<br>![Stars](https://img.shields.io/github/stars/yeppp27/Q-Adapt.svg?style=social&label=Star) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) | arXiv | 2025-04 | — |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2025-03 | — |
| [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) · PURE | ICCV | 2025-03 | [GitHub](https://github.com/nonwhy/PURE)<br>![Stars](https://img.shields.io/github/stars/nonwhy/PURE.svg?style=social&label=Star) |
| [**Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution**](https://openaccess.thecvf.com/content/CVPR2025/html/You_Teaching_Large_Language_Models_to_Regress_Accurate_Image_Quality_Scores_CVPR_2025_paper.html) † | CVPR | 2025-01 | [GitHub](https://github.com/zhiyuanyou/DeQA-Score)<br>![Stars](https://img.shields.io/github/stars/zhiyuanyou/DeQA-Score.svg?style=social&label=Star) |
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) | arXiv | 2024-12 | — |
| [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/robbyant-research/MagicQuill)<br>![Stars](https://img.shields.io/github/stars/robbyant-research/MagicQuill.svg?style=social&label=Star) |
| [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) ‡ | NeurIPS | 2024-10 | [GitHub](https://github.com/SkyworkAI/Vitron)<br>![Stars](https://img.shields.io/github/stars/SkyworkAI/Vitron.svg?style=social&label=Star) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) | NeurIPS | 2024-07 | — |
| [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) | ECCV | 2024-07 | [GitHub](https://github.com/IntMeGroup/UniProcessor)<br>![Stars](https://img.shields.io/github/stars/IntMeGroup/UniProcessor.svg?style=social&label=Star) |
| [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://arxiv.org/abs/2405.18842) † | [TIP](https://doi.org/10.1109/tip.2025.3639998) | 2024-05 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) ‡ | CVPR | 2024-01 | [GitHub](https://github.com/jianzongwu/Language-Driven-Video-Inpainting)<br>![Stars](https://img.shields.io/github/stars/jianzongwu/Language-Driven-Video-Inpainting.svg?style=social&label=Star) |
| [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) † | ECCV | 2023-12 | [GitHub](https://github.com/XPixelGroup/DepictQA)<br>![Stars](https://img.shields.io/github/stars/XPixelGroup/DepictQA.svg?style=social&label=Star) |
| [**Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels**](https://proceedings.mlr.press/v235/wu24ah.html) † | ICML | 2023-12 | [GitHub](https://github.com/Q-Future/Q-Align)<br>![Stars](https://img.shields.io/github/stars/Q-Future/Q-Align.svg?style=social&label=Star) |
| [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) ‡ | ECCV | 2023-11 | [GitHub](https://github.com/JIA-Lab-research/LLMGA)<br>![Stars](https://img.shields.io/github/stars/JIA-Lab-research/LLMGA.svg?style=social&label=Star) |
| [**Q-Instruct: Improving Low-Level Visual Abilities for Multi-Modality Foundation Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Q-Instruct_Improving_Low-level_Visual_Abilities_for_Multi-modality_Foundation_Models_CVPR_2024_paper.html) † | CVPR | 2023-11 | [GitHub](https://github.com/Q-Future/Q-Instruct)<br>![Stars](https://img.shields.io/github/stars/Q-Future/Q-Instruct.svg?style=social&label=Star) |
| [**Improved Baselines with Visual Instruction Tuning**](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html) † | CVPR | 2023-10 | [GitHub](https://github.com/haotian-liu/LLaVA)<br>![Stars](https://img.shields.io/github/stars/haotian-liu/LLaVA.svg?style=social&label=Star) |
| [**Guiding Instruction-based Image Editing via Multimodal Large Language Models**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f0e91b1314fa5eabf1d7ef6d1561ecec-Abstract-Conference.html) · MGIE ‡ | ICLR | 2023-09 | [Project](https://mllm-ie.github.io) |
| [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) † | CVPR | 2023-08 | [GitHub](https://github.com/JIA-Lab-research/LISA)<br>![Stars](https://img.shields.io/github/stars/JIA-Lab-research/LISA.svg?style=social&label=Star) |
| [**LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html) † | NeurIPS | 2023-06 | [GitHub](https://github.com/microsoft/LLaVA-Med)<br>![Stars](https://img.shields.io/github/stars/microsoft/LLaVA-Med.svg?style=social&label=Star) |
| [**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a6a435e75419a836fe47ab6793623e6-Abstract-Conference.html) † | NeurIPS | 2023-05 | [GitHub](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)<br>![Stars](https://img.shields.io/github/stars/salesforce/LAVIS.svg?style=social&label=Star) |
| [**Visual Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html) † | NeurIPS | 2023-04 | [GitHub](https://github.com/haotian-liu/LLaVA)<br>![Stars](https://img.shields.io/github/stars/haotian-liu/LLaVA.svg?style=social&label=Star) |
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) ‡ | EMNLP | 2023-03 | — |

[↑ Browse](#top)

<a id="efficient"></a>

### 1.3 Efficient tuning and alignment

[Adapters and low-rank updates](#adapters) · [Frozen backbone and trained interface](#interfaces) · [Reward-based alignment](#alignment)

<a id="adapters"></a>

#### 1.3.1 Adapters and low-rank updates · 87

The location of an update matters. LoRA-IR, TADiSR, ODTSR and ImIR apply low-rank updates to the restoration network. RestoreAgent and Q-Agent adapt the planner.

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Boosting Continual Blind Image Quality Assessment with Distribution-Guided Mixture-of-Experts Adapters**](https://arxiv.org/abs/2612.24309) † | arXiv | 2026-12 | — |
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) | arXiv | 2026-12 | — |
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) | arXiv | 2026-12 | — |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) † | arXiv | 2026-11 | — |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) | arXiv | 2026-11 | — |
| [**Beyond Additive Composition: Interventional Modeling of State-Dependent Cross-Degradation Responses for Composite Image Restoration**](https://arxiv.org/abs/2611.23889) | arXiv | 2026-11 | — |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) | arXiv | 2026-11 | — |
| [**Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit**](https://arxiv.org/abs/2611.22564) † | arXiv | 2026-11 | — |
| [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) † | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/agentic-ct-iqa)<br>![Stars](https://img.shields.io/github/stars/itu-biai/agentic-ct-iqa.svg?style=social&label=Star) |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) ‡ | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) | [ECCVW](https://medfmb.github.io/) | 2026-10 | — |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) | arXiv | 2026-10 | — |
| [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) | arXiv | 2026-10 | [GitHub](https://github.com/heli-qi/EORestore-Agent) |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) ‡ | WACV 2027 (accepted) | 2026-10 | — |
| [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) | arXiv | 2026-10 | [GitHub](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) | arXiv | 2026-09 | — |
| [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) | [ACCV](https://accv2026.org/conference-program/) | 2026-09 | [GitHub](https://github.com/suleymanaslan/imir)<br>![Stars](https://img.shields.io/github/stars/suleymanaslan/imir.svg?style=social&label=Star) |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://arxiv.org/abs/2609.24768) | [ACM MM](https://doi.org/10.1145/3767308.3835726) | 2026-09 | — |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) † | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) † | ICML | 2026-07 | — |
| [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://arxiv.org/abs/2607.27898) | [ISPRS JPRS](https://doi.org/10.1016/j.isprsjprs.2026.07.028) | 2026-07 | [GitHub](https://github.com/zzaiyan/CoRE-UIR) |
| [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) † | arXiv | 2026-07 | [GitHub](https://github.com/sunwei925/DroneIQA-VLE)<br>![Stars](https://img.shields.io/github/stars/sunwei925/DroneIQA-VLE.svg?style=social&label=Star) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://arxiv.org/abs/2607.16742) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3716410) | 2026-07 | — |
| [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://arxiv.org/abs/2612.14971) | [IoT-J](https://doi.org/10.1109/jiot.2026.3711070) | 2026-07* | [GitHub](https://github.com/liujianpu/PTFuse)<br>![Stars](https://img.shields.io/github/stars/liujianpu/PTFuse.svg?style=social&label=Star) |
| [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://arxiv.org/abs/2606.07938) † | [QoMEX](https://doi.org/10.1109/qomex69967.2026.11618383) | 2026-06 | [GitHub](https://github.com/swarna96/DAL-PCQA)<br>![Stars](https://img.shields.io/github/stars/swarna96/DAL-PCQA.svg?style=social&label=Star) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) † | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) † | arXiv | 2026-06 | — |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) ‡ | arXiv | 2026-06 | — |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) † | arXiv | 2026-06 | — |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) † | arXiv | 2026-05 | — |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) ‡ | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner) |
| [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) ‡ | arXiv | 2026-05 | [GitHub](https://github.com/GeorgeMLP/sketch_edit)<br>![Stars](https://img.shields.io/github/stars/GeorgeMLP/sketch_edit.svg?style=social&label=Star) |
| [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/NothingIknow/VLM-CC) |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Zhang_Redefining_Quality_Criteria_and_Distance-Aware_Score_Modeling_for_Image_Editing_CVPRW_2026_paper.html) † | CVPRW | 2026-04 | — |
| [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) † | arXiv | 2026-04 | [GitHub](https://github.com/wesar1/UniEditBench) |
| [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://arxiv.org/abs/2604.27375) | [SIGGRAPH](https://doi.org/10.1145/3799902.3811065) | 2026-04 | [GitHub](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://openalex.org/works/W7138055605) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38261) | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) † | ECCV | 2026-03 | [GitHub](https://github.com/IntMeGroup/EditHF)<br>![Stars](https://img.shields.io/github/stars/IntMeGroup/EditHF.svg?style=social&label=Star) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://arxiv.org/abs/2603.19775) † | [Displays](https://doi.org/10.1016/j.displa.2026.103494) | 2026-03 | — |
| [**Real-world unified denoising for multi-organ fast MRI: a large-scale prospective validation**](https://www.nature.com/articles/s41746-026-02548-y) | npj Digital Medicine | 2026-03 | [GitHub](https://github.com/cgqzsyc/Real-world_MRI_Denoising)<br>![Stars](https://img.shields.io/github/stars/cgqzsyc/Real-world_MRI_Denoising.svg?style=social&label=Star) |
| [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/saic-fi/RAR)<br>![Stars](https://img.shields.io/github/stars/saic-fi/RAR.svg?style=social&label=Star) |
| [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) † | CVPR | 2026-03 | [Data](https://github.com/shreshthsaini/Beyond8Bits) |
| [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://arxiv.org/abs/2602.23890) | [TIP](https://doi.org/10.1109/tip.2026.3671639) | 2026-02 | [GitHub](https://github.com/nathan66666/DACESR) |
| [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) † | CVPR | 2026-02 | [GitHub](https://github.com/FluoCLIP/FluoCLIP) |
| [**Edit2Restore: Few-Shot Image Restoration via Parameter-Efficient Adaptation of Pre-trained Editing Models**](https://arxiv.org/abs/2601.03391) | LoViF @ ECCV 2026 (accepted) | 2026-01 | [GitHub](https://github.com/makinyilmaz/Edit2Restore)<br>![Stars](https://img.shields.io/github/stars/makinyilmaz/Edit2Restore.svg?style=social&label=Star) |
| [**Vision-Language Model Guided Image Restoration**](https://arxiv.org/abs/2512.17292) | [IVC](https://doi.org/10.1016/j.imavis.2026.106091) | 2025-12 | — |
| [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://arxiv.org/abs/2511.10896) | [AAAI](https://doi.org/10.1609/aaai.v40i7.37451) | 2025-11 | [GitHub](https://github.com/Jiabo-Liu/CLIPPan)<br>![Stars](https://img.shields.io/github/stars/Jiabo-Liu/CLIPPan.svg?style=social&label=Star) |
| [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) | Scientific Reports | 2025-11 | [Data](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| [**One-Step Diffusion Transformer for Controllable Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_One-Step_Diffusion_Transformer_for_Controllable_Real-World_Image_Super-Resolution_CVPR_2026_paper.html) · ODTSR | CVPR | 2025-11 | [GitHub](https://github.com/RedMediaTech/ODTSR)<br>![Stars](https://img.shields.io/github/stars/RedMediaTech/ODTSR.svg?style=social&label=Star) |
| [**Revisiting MLLM Based Image Quality Assessment: Errors and Remedy**](https://arxiv.org/abs/2511.07812) † | [AAAI](https://doi.org/10.1609/aaai.v40i11.37908) | 2025-11 | [GitHub](https://github.com/2kxx/Q-Scorer)<br>![Stars](https://img.shields.io/github/stars/2kxx/Q-Scorer.svg?style=social&label=Star) |
| [**Semantics and Content Matter: Towards Multi-Prior Hierarchical Mamba for Image Deraining**](https://arxiv.org/abs/2511.13113) | [AAAI](https://doi.org/10.1609/aaai.v40i14.38213) | 2025-11 | — |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://arxiv.org/abs/2510.08508) | [JSTSP](https://doi.org/10.1109/jstsp.2025.3627128) | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**PixTalk: Controlling Photorealistic Image Processing and Editing with Language**](https://openaccess.thecvf.com/content/ICCV2025/html/Conde_PixTalk_Controlling_Photorealistic_Image_Processing_and_Editing_with_Language_ICCV_2025_paper.html) | ICCV | 2025-10 | [Project](https://github.com/mv-lab/pixtalk) |
| [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) † | WACV | 2025-09 | [GitHub](https://github.com/drkkgy/NR_IQA_AGM)<br>![Stars](https://img.shields.io/github/stars/drkkgy/NR_IQA_AGM.svg?style=social&label=Star) |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) | IJCAI | 2025-08 | — |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) | arXiv | 2025-08 | — |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) | Scientific Reports | 2025-08 | — |
| [**Demystifying the Visual Quality Paradox in Multimodal Large Language Models**](https://arxiv.org/abs/2506.15645) † | arXiv | 2025-06 | — |
| [**Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html) · TADiSR | NeurIPS | 2025-06 | [GitHub](https://github.com/mingcv/TADiSR)<br>![Stars](https://img.shields.io/github/stars/mingcv/TADiSR.svg?style=social&label=Star) |
| [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) | NeurIPS | 2025-05 | [GitHub](https://github.com/bryanswkim/Chain-of-Zoom)<br>![Stars](https://img.shields.io/github/stars/bryanswkim/Chain-of-Zoom.svg?style=social&label=Star) |
| [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://arxiv.org/abs/2505.23010) | [TGRS](https://doi.org/10.1109/tgrs.2025.3612420) | 2025-05 | [GitHub](https://github.com/Mr-Bamboo/SeG-SR)<br>![Stars](https://img.shields.io/github/stars/Mr-Bamboo/SeG-SR.svg?style=social&label=Star) |
| [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) † | ICCV | 2025-05 | [GitHub](https://github.com/aimagelab/DICE) |
| [**Controlling vision-language model for enhancing image restoration**](https://openalex.org/works/W4409252419) | [IVC](https://doi.org/10.1016/j.imavis.2025.105538) | 2025-04* | — |
| [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) † | arXiv | 2025-04 | [GitHub](https://github.com/yeppp27/Q-Adapt) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) | arXiv | 2025-04 | — |
| [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) · VLU-Net | CVPR | 2025-03 | [GitHub](https://github.com/xianggkl/VLU-Net) |
| [**HealthGPT: A Medical Large Vision-Language Model for Unifying Comprehension and Generation via Heterogeneous Knowledge Adaptation**](https://proceedings.mlr.press/v267/lin25n.html) | ICML | 2025-02 | [GitHub](https://github.com/ZJU4HealthCare/HealthGPT)<br>![Stars](https://img.shields.io/github/stars/ZJU4HealthCare/HealthGPT.svg?style=social&label=Star) |
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) | arXiv | 2024-12 | — |
| [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://www.researchsquare.com/article/rs-5715761/latest.pdf) | [TVC](https://doi.org/10.1007/s00371-026-04362-9) | 2024-12 | [GitHub](https://github.com/QianfengY/TVI-Derain)<br>![Stars](https://img.shields.io/github/stars/QianfengY/TVI-Derain.svg?style=social&label=Star) |
| [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/robbyant-research/MagicQuill) |
| [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://arxiv.org/abs/2411.15922) | [TGRS](https://doi.org/10.1109/tgrs.2026.3660506) | 2024-11 | [GitHub](https://github.com/chingheng0808/PromptHSI)<br>![Stars](https://img.shields.io/github/stars/chingheng0808/PromptHSI.svg?style=social&label=Star) |
| [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) · AgenticIR | ICLR | 2024-10 | [GitHub](https://github.com/Kaiwen-Zhu/AgenticIR)<br>![Stars](https://img.shields.io/github/stars/Kaiwen-Zhu/AgenticIR.svg?style=social&label=Star) |
| [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) | arXiv | 2024-10 | [GitHub](https://github.com/shallowdream204/LoRA-IR) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) | NeurIPS | 2024-07 | — |
| [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) † | arXiv | 2024-06 | [GitHub](https://github.com/zht8506/UniQA)<br>![Stars](https://img.shields.io/github/stars/zht8506/UniQA.svg?style=social&label=Star) |
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) | arXiv | 2024-06 | — |
| [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://arxiv.org/abs/2405.18842) † | [TIP](https://doi.org/10.1109/tip.2025.3639998) | 2024-05 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**MoVA: Adapting Mixture of Vision Experts to Multimodal Context**](https://neurips.cc/virtual/2024/poster/93279) † | NeurIPS | 2024-04 | [GitHub](https://github.com/TempleX98/MoVA)<br>![Stars](https://img.shields.io/github/stars/TempleX98/MoVA.svg?style=social&label=Star) |
| [**Incorporating Visual Experts to Resolve the Information Loss in Multimodal Large Language Models**](https://doi.org/10.24963/ijcai.2025/123) † | IJCAI | 2024-01 | — |
| [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) † | ECCV | 2023-12 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) · MPerceiver | CVPR | 2023-12 | [GitHub](https://github.com/hhb072/MPerceiver-Code)<br>![Stars](https://img.shields.io/github/stars/hhb072/MPerceiver-Code.svg?style=social&label=Star) |
| [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/cswry/SeeSR) |
| [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) † | CVPR | 2023-08 | [GitHub](https://github.com/JIA-Lab-research/LISA) |
| [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) † | CVPR | 2023-03 | [GitHub](https://github.com/google-research/google-research/tree/master/vila)<br>![Stars](https://img.shields.io/github/stars/google-research/google-research.svg?style=social&label=Star) |
| [**LoRA: Low-Rank Adaptation of Large Language Models**](https://iclr.cc/virtual/2022/poster/6319) † | ICLR | 2021-06 | [GitHub](https://github.com/microsoft/LoRA)<br>![Stars](https://img.shields.io/github/stars/microsoft/LoRA.svg?style=social&label=Star) |
| [**Parameter-Efficient Transfer Learning for NLP**](https://proceedings.mlr.press/v97/houlsby19a.html) † | ICML | 2019-02 | [GitHub](https://github.com/google-research/adapter-bert)<br>![Stars](https://img.shields.io/github/stars/google-research/adapter-bert.svg?style=social&label=Star) |

[↑ Browse](#top)

<a id="interfaces"></a>

#### 1.3.2 Frozen backbone and trained interface · 59

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) † | arXiv | 2026-12 | — |
| [**FourRestore: Exploring Lightweight Architectures for Composite Image Restoration**](https://arxiv.org/abs/2612.13873) | WVAQ @ WACV 2027 (accepted) | 2026-12 | — |
| [**Looped Conditioning for Generative Image Restoration**](https://arxiv.org/abs/2612.10918) | arXiv | 2026-12 | — |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) | arXiv | 2026-11 | — |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) | arXiv | 2026-10 | — |
| [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) † | arXiv | 2026-10 | [GitHub](https://github.com/lolo123-123/VGCap)<br>![Stars](https://img.shields.io/github/stars/lolo123-123/VGCap.svg?style=social&label=Star) |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) | [ECCVW](https://medfmb.github.io/) | 2026-10 | — |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) | arXiv | 2026-10 | — |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) ‡ | WACV 2027 (accepted) | 2026-10 | — |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) | NeurIPS | 2026-09 | — |
| [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) | [ACCV](https://accv2026.org/conference-program/) | 2026-09 | [GitHub](https://github.com/suleymanaslan/imir) |
| [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) ‡ | arXiv | 2026-08 | [GitHub](https://github.com/Cad-Kernel/MIRAGE-CAD)<br>![Stars](https://img.shields.io/github/stars/Cad-Kernel/MIRAGE-CAD.svg?style=social&label=Star) |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) | arXiv | 2026-08 | — |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) † | ICML | 2026-07 | — |
| [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://arxiv.org/abs/2607.27898) | [ISPRS JPRS](https://doi.org/10.1016/j.isprsjprs.2026.07.028) | 2026-07 | [GitHub](https://github.com/zzaiyan/CoRE-UIR) |
| [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://arxiv.org/abs/2608.06939) | [TIP](https://doi.org/10.1109/tip.2026.3715751) | 2026-07 | [GitHub](https://github.com/fanamber831/DCMPC-Net)<br>![Stars](https://img.shields.io/github/stars/fanamber831/DCMPC-Net.svg?style=social&label=Star) |
| [**Stage-Aware Robust Multimodal Prior Guidance for Diffusion-Based Image Super-Resolution**](https://www.mdpi.com/2079-9292/15/14/3059) | Electronics | 2026-07 | — |
| [**CMDiff: Cross Modality Guidance for Guided Thermal Super-Resolution with Diffusion Models**](https://arxiv.org/abs/2612.25995) | [IJCNN](https://doi.org/10.1109/ijcnn69854.2026.11728971) | 2026-06 | [GitHub](https://github.com/xjcong404/CMDiff)<br>![Stars](https://img.shields.io/github/stars/xjcong404/CMDiff.svg?style=social&label=Star) |
| [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://arxiv.org/abs/2606.16799) † | [ICME](https://doi.org/10.1109/ICME66108.2026.11790760) | 2026-06 | [GitHub](https://github.com/YMlinfeng/MST-CLIPIQA) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) † | arXiv | 2026-06 | — |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) ‡ | arXiv | 2026-06 | — |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) † | arXiv | 2026-06 | — |
| [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) † | CVPRW | 2026-05 | [GitHub](https://github.com/yousranb/CT-DEGRADBENCH)<br>![Stars](https://img.shields.io/github/stars/yousranb/CT-DEGRADBENCH.svg?style=social&label=Star) |
| [**CDSM-Net: Mixed Degradation-Aware Image Restoration via Vision–Language Guidance and Multi-Label Semantic Modulation**](https://ieeexplore.ieee.org/ielx8/6287639/11323511/11455055.pdf?arnumber=11455055) | [IEEE Access](https://doi.org/10.1109/access.2026.3677023) | 2026-03 | — |
| [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/saic-fi/RAR) |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://arxiv.org/abs/2602.03558) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3734768) | 2026-02 | — |
| [**FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_FAPE-IR_Frequency-Aware_Planning_and_Execution_Framework_for_All-in-One_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2025-11 | [GitHub](https://github.com/Programmergg/FAPE-IR)<br>![Stars](https://img.shields.io/github/stars/Programmergg/FAPE-IR.svg?style=social&label=Star) |
| [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) † | arXiv | 2025-11 | [GitHub](https://github.com/itu-biai/medsiglip-ldct-iqa)<br>![Stars](https://img.shields.io/github/stars/itu-biai/medsiglip-ldct-iqa.svg?style=social&label=Star) |
| [**GaussianVision: Vision-Language Alignment from Compressed Image Representations using 2D Gaussian Splatting**](https://openaccess.thecvf.com/content/CVPR2026/html/Omri_GaussianVision_Vision-Language_Alignment_from_Compressed_Image_Representations_using_2D_Gaussian_CVPR_2026_paper.html) † | CVPR | 2025-09 | [GitHub](https://github.com/Tambe-Lab/GaussianVision)<br>![Stars](https://img.shields.io/github/stars/Tambe-Lab/GaussianVision.svg?style=social&label=Star) |
| [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://arxiv.org/abs/2606.07024) ‡ | [IEEE Access](https://doi.org/10.1109/access.2025.3604810) | 2025-09 | [GitHub](https://github.com/mskimS2/GuideCAD)<br>![Stars](https://img.shields.io/github/stars/mskimS2/GuideCAD.svg?style=social&label=Star) |
| [**LucidFlux: Caption-Free Universal Image Restoration via a Large-Scale Diffusion Transformer**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8ac80f6cdd1fffc43a4ba4ba49f40186-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/W2GenAI-Lab/LucidFlux)<br>![Stars](https://img.shields.io/github/stars/W2GenAI-Lab/LucidFlux.svg?style=social&label=Star) |
| [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) † | WACV | 2025-09 | [GitHub](https://github.com/drkkgy/NR_IQA_AGM) |
| [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) † | NeurIPS | 2025-05 | [GitHub](https://github.com/PKU-YuanGroup/ImgEdit)<br>![Stars](https://img.shields.io/github/stars/PKU-YuanGroup/ImgEdit.svg?style=social&label=Star) |
| [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) † | arXiv | 2025-04 | [GitHub](https://github.com/yeppp27/Q-Adapt) |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://arxiv.org/abs/2504.08219) | [ICME](https://doi.org/10.1109/icme59968.2025.11209564) | 2025-04 | — |
| [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://arxiv.org/abs/2503.09013) | [TIP](https://doi.org/10.1109/tip.2025.3627860) | 2025-03 | [GitHub](https://github.com/RongxinL/CyclicPrompt)<br>![Stars](https://img.shields.io/github/stars/RongxinL/CyclicPrompt.svg?style=social&label=Star) |
| [**FLAME: Frozen Large Language Models Enable Data-Efficient Language-Image Pre-training**](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_FLAME_Frozen_Large_Language_Models_Enable_Data-Efficient_Language-Image_Pre-training_CVPR_2025_paper.html) † | CVPR | 2024-11 | [GitHub](https://github.com/MIV-XJTU/FLAME)<br>![Stars](https://img.shields.io/github/stars/MIV-XJTU/FLAME.svg?style=social&label=Star) |
| [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://arxiv.org/abs/2411.15922) | [TGRS](https://doi.org/10.1109/tgrs.2026.3660506) | 2024-11 | [GitHub](https://github.com/chingheng0808/PromptHSI) |
| [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) | arXiv | 2024-10 | [GitHub](https://github.com/shallowdream204/LoRA-IR) |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://arxiv.org/abs/2407.03636) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3629686) | 2024-07 | — |
| [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) | ECCV | 2024-07 | [GitHub](https://github.com/IntMeGroup/UniProcessor) |
| [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) † | arXiv | 2024-06 | [GitHub](https://github.com/zht8506/UniQA) |
| [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) | arXiv | 2024-05 | [GitHub](https://github.com/bytetriper/LM4LV)<br>![Stars](https://img.shields.io/github/stars/bytetriper/LM4LV.svg?style=social&label=Star) |
| [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) · V2L-Tokenizer | CVPR | 2024-03 | [GitHub](https://github.com/zh460045050/V2L-Tokenizer)<br>![Stars](https://img.shields.io/github/stars/zh460045050/V2L-Tokenizer.svg?style=social&label=Star) |
| [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://arxiv.org/abs/2403.06128) | [BIBM](https://doi.org/10.1109/bibm62325.2024.10822519) | 2024-03 | [GitHub](https://github.com/hao1635/LEDA)<br>![Stars](https://img.shields.io/github/stars/hao1635/LEDA.svg?style=social&label=Star) |
| [**Transfer CLIP for Generalizable Image Denoising**](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Transfer_CLIP_for_Generalizable_Image_Denoising_CVPR_2024_paper.html) · CLIPDenoising | CVPR | 2024-03 | [GitHub](https://github.com/alwaysuu/CLIPDenoising)<br>![Stars](https://img.shields.io/github/stars/alwaysuu/CLIPDenoising.svg?style=social&label=Star) |
| [**Incorporating Visual Experts to Resolve the Information Loss in Multimodal Large Language Models**](https://doi.org/10.24963/ijcai.2025/123) † | IJCAI | 2024-01 | — |
| [**InstructIR: High-Quality Image Restoration Following Human Instructions**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5238_ECCV_2024_paper.php) | ECCV | 2024-01 | [GitHub](https://github.com/mv-lab/InstructIR)<br>![Stars](https://img.shields.io/github/stars/mv-lab/InstructIR.svg?style=social&label=Star) |
| [**Improving Image Restoration through Removing Degradations in Textual Representations**](https://openaccess.thecvf.com/content/CVPR2024/html/Lin_Improving_Image_Restoration_through_Removing_Degradations_in_Textual_Representations_CVPR_2024_paper.html) | CVPR | 2023-12 | [GitHub](https://github.com/mrluin/TextualDegRemoval)<br>![Stars](https://img.shields.io/github/stars/mrluin/TextualDegRemoval.svg?style=social&label=Star) |
| [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) · MPerceiver | CVPR | 2023-12 | [GitHub](https://github.com/hhb072/MPerceiver-Code) |
| [**CoSeR: Bridging image and language for cognitive super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_CoSeR_Bridging_Image_and_Language_for_Cognitive_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-11 | [Project](https://github.com/VINHYU/CoSeR) |
| [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) · DA-CLIP | ICLR | 2023-10 | [GitHub](https://github.com/Algolzw/daclip-uir) |
| [**Frozen Transformers in Language Models Are Effective Visual Encoder Layers**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/03cd3cf3f74d4f9ce5958de269960884-Abstract-Conference.html) † | ICLR | 2023-10 | [GitHub](https://github.com/ziqipang/LM4VisualEncoding)<br>![Stars](https://img.shields.io/github/stars/ziqipang/LM4VisualEncoding.svg?style=social&label=Star) |
| [**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a6a435e75419a836fe47ab6793623e6-Abstract-Conference.html) † | NeurIPS | 2023-05 | [GitHub](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) |
| [**Prismer: A Vision-Language Model with Multi-Task Experts**](https://arxiv.org/abs/2303.02506) † | [TMLR](https://openreview.net/forum?id=R7H43YD6Lo) | 2023-03 | [GitHub](https://github.com/NVlabs/prismer)<br>![Stars](https://img.shields.io/github/stars/NVlabs/prismer.svg?style=social&label=Star) |
| [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) † | CVPR | 2023-03 | [GitHub](https://github.com/google-research/google-research/tree/master/vila) |
| [**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**](https://proceedings.mlr.press/v202/li23q.html) † | ICML | 2023-01 | [GitHub](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)<br>![Stars](https://img.shields.io/github/stars/salesforce/LAVIS.svg?style=social&label=Star) |
| [**Grounding Language Models to Images for Multimodal Inputs and Outputs**](https://icml.cc/virtual/2023/poster/24921) † | ICML | 2023-01 | [GitHub](https://github.com/kohjingyu/fromage)<br>![Stars](https://img.shields.io/github/stars/kohjingyu/fromage.svg?style=social&label=Star) |
| [**Flamingo: a Visual Language Model for Few-Shot Learning**](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html) † | NeurIPS | 2022-04 | [Project](https://deepmind.google/blog/tackling-multiple-tasks-with-a-single-visual-language-model/) |

[↑ Browse](#top)

<a id="alignment"></a>

#### 1.3.3 Reward-based alignment · 57

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) | arXiv | 2026-12 | — |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) | arXiv | 2026-11 | — |
| [**NightIQA: A Comprehensive Dataset and Benchmark for MLLM-Based Nighttime Image Quality Assessment**](https://arxiv.org/abs/2611.04811) † | WACV 2027 (accepted) | 2026-11 | — |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) | arXiv | 2026-11 | — |
| [**AdaRetouch: An Interleaved Vision-Language Agent for Adaptive Multi-Turn Image Retouching**](https://aclanthology.org/2026.emnlp-main.1565/) | EMNLP | 2026-10 | — |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) ‡ | arXiv | 2026-10 | — |
| [**Of Chains and Gains: What Reinforcement Learning changes on Reasoning-based Image Quality Assessment**](https://arxiv.org/abs/2610.33203) † | arXiv | 2026-10 | — |
| [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://arxiv.org/abs/2610.08698) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3835531) | 2026-10 | [GitHub](https://github.com/ggaojian/PrimitiveCAD) |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) † | arXiv | 2026-10 | — |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) | arXiv | 2026-09 | — |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) † | arXiv | 2026-09 | — |
| [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) † | AAAI 2027 (accepted) | 2026-08 | [GitHub](https://github.com/jyfu-vcl/CodecArena_public)<br>![Stars](https://img.shields.io/github/stars/jyfu-vcl/CodecArena_public.svg?style=social&label=Star) |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://arxiv.org/abs/2608.24020) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3836503) | 2026-08 | — |
| [**MR-IQA-2: Faithful Image Quality Reflection via Fine-Grained Credit Assignment**](https://arxiv.org/abs/2608.18579) † | arXiv | 2026-08 | [GitHub](https://github.com/RobinY99/MR-IQA-2)<br>![Stars](https://img.shields.io/github/stars/RobinY99/MR-IQA-2.svg?style=social&label=Star) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) † | arXiv | 2026-08 | — |
| [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) † | ECCV | 2026-07 | [GitHub](https://github.com/zibuyu-02/IQA-T1) |
| [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) ‡ | ASME IDETC/CIE | 2026-07 | [GitHub](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) ‡ | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) | CVPR Findings | 2026-06 | [GitHub](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) ‡ | EMNLP | 2026-06 | — |
| [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) | ICML | 2026-06 | [GitHub](https://github.com/PolyX-Research/Robust-U1)<br>![Stars](https://img.shields.io/github/stars/PolyX-Research/Robust-U1.svg?style=social&label=Star) |
| [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) † | NeurIPS | 2026-06 | [GitHub](https://github.com/narthchin/Tool-IQA) |
| [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) † | NeurIPS | 2026-06 | [GitHub](https://github.com/nianbai006/SDG) |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) ‡ | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner) |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) ‡ | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) | NeurIPS | 2026-05 | [GitHub](https://github.com/xsyshuishui/Opera)<br>![Stars](https://img.shields.io/github/stars/xsyshuishui/Opera.svg?style=social&label=Star) |
| [**Stable-Layers: Fine-Tuning Image Layer Decomposition Models with VLM-Scored Reinforcement Learning**](https://arxiv.org/abs/2605.30257) ‡ | arXiv | 2026-05 | [GitHub](https://github.com/Stability-AI/Stable-Layers)<br>![Stars](https://img.shields.io/github/stars/Stability-AI/Stable-Layers.svg?style=social&label=Star) |
| [**EditCaption: Human-Refined SFT and HAE-DPO for Image Editing Instruction Synthesis**](https://arxiv.org/abs/2604.08213) ‡ | arXiv | 2026-04 | — |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2026-04 | — |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) † | arXiv | 2026-04 | — |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) † | AAAI 2027 (accepted) | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://arxiv.org/abs/2604.27375) | [SIGGRAPH](https://doi.org/10.1145/3799902.3811065) | 2026-04 | [GitHub](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) † | arXiv | 2026-03 | [GitHub](https://github.com/YuxuanJJ/Q-Tacit) |
| [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) † | CVPR | 2026-03 | [Data](https://github.com/shreshthsaini/Beyond8Bits) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) | ECCV | 2026-03 | — |
| [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) ‡ | ICML | 2026-02 | [GitHub](https://github.com/langmanbusi/CoCoEdit)<br>![Stars](https://img.shields.io/github/stars/langmanbusi/CoCoEdit.svg?style=social&label=Star) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) | arXiv | 2026-02 | — |
| [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) † | arXiv | 2026-01 | [GitHub](https://github.com/aba122/Q-Hawkeye)<br>![Stars](https://img.shields.io/github/stars/aba122/Q-Hawkeye.svg?style=social&label=Star) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) † | NeurIPS | 2026-01 | — |
| [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://arxiv.org/abs/2601.02918) † | [ECCV](https://doi.org/10.1007/978-3-032-37026-6_34) | 2026-01 | [GitHub](https://github.com/EthanLiang99/Zoom-IQA) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://arxiv.org/abs/2512.06328) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i8.37544) | 2025-12 | — |
| [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) ‡ | ECCV | 2025-12 | [GitHub](https://github.com/JIA-Lab-research/RePlan)<br>![Stars](https://img.shields.io/github/stars/JIA-Lab-research/RePlan.svg?style=social&label=Star) |
| [**Robust-R1: Degradation-Aware Reasoning for Robust Visual Understanding**](https://arxiv.org/abs/2512.17532) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i11.37902) | 2025-12 | [GitHub](https://github.com/jqtangust/Robust-R1) |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) ‡ | arXiv | 2025-11 | — |
| [**UniGen-1.5: Enhancing Image Generation and Editing through Reward Unification in RL**](https://openaccess.thecvf.com/content/CVPR2026/html/Tian_UniGen-1.5_Enhancing_Image_Generation_and_Editing_through_Reward_Unification_in_CVPR_2026_paper.html) ‡ | CVPR | 2025-11 | [GitHub](https://github.com/apple-aiml-research/ml-unigen)<br>![Stars](https://img.shields.io/github/stars/apple-aiml-research/ml-unigen.svg?style=social&label=Star) |
| [**Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) † | ICLR | 2025-09 | [GitHub](https://github.com/bytedance/EvoQuality)<br>![Stars](https://img.shields.io/github/stars/bytedance/EvoQuality.svg?style=social&label=Star) |
| [**Refine-IQA: Multi-Stage Reinforcement Finetuning for Perceptual Image Quality Assessment**](https://arxiv.org/abs/2508.03763) † | [AAAI](https://doi.org/10.1609/aaai.v40i27.39387) | 2025-08 | [GitHub](https://github.com/jzhws/VisualQualityAssessment-RL-Trainer)<br>![Stars](https://img.shields.io/github/stars/jzhws/VisualQualityAssessment-RL-Trainer.svg?style=social&label=Star) |
| [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) | NeurIPS | 2025-06 | [GitHub](https://github.com/LYL1015/JarvisArt) |
| [**Q-Ponder: A Unified Training Pipeline for Reasoning-based Visual Quality Assessment**](https://arxiv.org/abs/2506.05384) † | arXiv | 2025-06 | [Project](https://github.com/vivoCameraResearch/Q-Ponder) |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1) |
| [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) | CVPR | 2025-06 | [GitHub](https://github.com/alexlai2860/SnowMaster)<br>![Stars](https://img.shields.io/github/stars/alexlai2860/SnowMaster.svg?style=social&label=Star) |
| [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://arxiv.org/abs/2506.18564) † | [AAAI](https://doi.org/10.1609/aaai.v40i15.38285) | 2025-06 | [GitHub](https://github.com/xuanyuzhang21/VQ-Insight)<br>![Stars](https://img.shields.io/github/stars/xuanyuzhang21/VQ-Insight.svg?style=social&label=Star) |
| [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) | NeurIPS | 2025-05 | [GitHub](https://github.com/bryanswkim/Chain-of-Zoom) |
| [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) | CVPR | 2025-04 | [GitHub](https://github.com/LYL1015/JarvisIR) |
| [**StylerDALLE: Language-Guided Style Transfer Using a Vector-Quantized Tokenizer of a Large-Scale Generative Model**](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_StylerDALLE_Language-Guided_Style_Transfer_Using_a_Vector-Quantized_Tokenizer_of_a_ICCV_2023_paper.html) ‡ | ICCV | 2023-03 | [GitHub](https://github.com/zipengxuc/StylerDALLE)<br>![Stars](https://img.shields.io/github/stars/zipengxuc/StylerDALLE.svg?style=social&label=Star) |

[↑ Browse](#top)

<a id="auxiliary"></a>

## 2 VLM as Auxiliary

A separate model or tool reconstructs the image. Follow the signal from the language or vision-language model to see what it contributes.

[Semantic Provider](#semantics) · [Degradation Interpreter](#degradation) · [Quality Evaluator](#quality) · [Intelligent Controller](#controller)

<a id="semantics"></a>

### 2.1 Semantic Provider

What should the image contain? A caption, feature or region specifies the content to preserve or reconstruct.

[Caption and text conditioning](#caption) · [Embedding and feature conditioning](#embeddings) · [Region and subject awareness](#regions)

<a id="caption"></a>

#### 2.1.1 Caption and text conditioning · 216

**2026**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation**](https://arxiv.org/abs/2612.18421) | arXiv | 2026-12 | — |
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) | arXiv | 2026-12 | — |
| [**EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement**](https://arxiv.org/abs/2612.16763) | arXiv | 2026-12 | — |
| [**HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration**](https://neurips.cc/virtual/2026/poster/155031) | NeurIPS | 2026-12 | [GitHub](https://github.com/SamsungLabs/HalluciText)<br>![Stars](https://img.shields.io/github/stars/SamsungLabs/HalluciText.svg?style=social&label=Star) |
| [**SlideIt: Translating Generative Visual Intent into Parametric Structure-Preserving Photo Editing**](https://arxiv.org/abs/2612.09990) | arXiv | 2026-12 | — |
| [**An Efficient Training Paradigm for Image Restoration via Improved Fréchet Loss**](https://arxiv.org/abs/2611.20805) | arXiv | 2026-11 | — |
| [**Beyond Resemblance: Image Fusion Reimagined**](https://arxiv.org/abs/2611.25453) | arXiv | 2026-11 | — |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) | arXiv | 2026-11 | — |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) | arXiv | 2026-11 | — |
| [**DetailScale-SR: Decoupling Restoration and Continuous Detail Control for Real-World Super-Resolution**](https://arxiv.org/abs/2611.24212) | arXiv | 2026-11 | [Project](https://modelscope.cn/models/DiffSynth-Studio/Qwen-Image-2.1-SR) |
| [**ProtoFusion: Protocol-Guided Prompt Refinement for Generative Infrared and Visible Image Fusion**](https://arxiv.org/abs/2611.02877) | arXiv | 2026-11 | [Project](https://erfect2020.github.io/ProtoFusion/) |
| [**Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning**](https://neurips.cc/virtual/2026/poster/150742) | NeurIPS | 2026-11 | [GitHub](https://github.com/jasonleex1995/TAISR_needs_Reasoning)<br>![Stars](https://img.shields.io/github/stars/jasonleex1995/TAISR_needs_Reasoning.svg?style=social&label=Star) |
| [**Single Image Super-Resolution via Semantic Prompt and Cross-Modal Training on Content Area**](https://arxiv.org/abs/2611.12025) | arXiv | 2026-11 | — |
| [**Text-Guided Semantic Gating Network Incorporated with Degradation Mask for Infrared-Visible Image Fusion**](https://openalex.org/works/W7225456016) | [ICIG](https://doi.org/10.1007/978-981-92-7192-4_4) | 2026-11 | — |
| [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://arxiv.org/abs/2609.01148) | [ECCV](https://doi.org/10.1007/978-3-032-37490-5_32) | 2026-09 | [GitHub](https://github.com/DragonisCV/EyeControl)<br>![Stars](https://img.shields.io/github/stars/DragonisCV/EyeControl.svg?style=social&label=Star) |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://doi.org/10.55092/aias20260008) | AIAS | 2026-09 | — |
| [**Paint Anything: Toward Any-Color Controllable Image Generation and Editing**](https://neurips.cc/virtual/2026/poster/149500) ‡ | NeurIPS | 2026-09 | — |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) | arXiv | 2026-08 | — |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://arxiv.org/abs/2608.14543) | [ECCV WS (LoViF)](https://openreview.net/forum?id=U8oZPCQSm3) | 2026-08 | — |
| [**OmniVR: Audio-Video Conditional Generation for Archival Footage Restoration**](https://arxiv.org/abs/2608.04224) | arXiv | 2026-08 | [GitHub](https://github.com/xin1u/OminiVR)<br>![Stars](https://img.shields.io/github/stars/xin1u/OminiVR.svg?style=social&label=Star) |
| [**Preserve More Details: Mitigating Content Drift in Real-World Image Super-Resolution**](https://arxiv.org/abs/2608.09373) | [ACM MM](https://doi.org/10.1145/3767308.3835295) | 2026-08 | — |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) | arXiv | 2026-08 | — |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) | arXiv | 2026-08 | — |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) | arXiv | 2026-08 | — |
| [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://arxiv.org/abs/2612.14971) | [IoT-J](https://doi.org/10.1109/jiot.2026.3711070) | 2026-07* | [GitHub](https://github.com/liujianpu/PTFuse) |
| [**Stage-Aware Robust Multimodal Prior Guidance for Diffusion-Based Image Super-Resolution**](https://www.mdpi.com/2079-9292/15/14/3059) | Electronics | 2026-07 | — |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://openalex.org/works/W7164191635) | [AIR](https://link.springer.com/article/10.1007/s10462-026-11602-w) | 2026-06 | — |
| [**Multimodal Image Colorization: Quantifying the Impact of Text-Conditioned Guidance on Grayscale-to-Color Translation**](https://arxiv.org/abs/2606.20722) | arXiv | 2026-06 | — |
| [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://arxiv.org/abs/2606.16401) | [BMVC](https://doi.org/10.5244/c.40.175) | 2026-06 | [GitHub](https://github.com/batuhanntosun/RG-FVR)<br>![Stars](https://img.shields.io/github/stars/batuhanntosun/RG-FVR.svg?style=social&label=Star) |
| [**TeleStyle V2: Beyond Content-Preserving Style Transfer with Self-Distillation and Distribution-Matching-Distillation**](https://arxiv.org/abs/2606.20709) ‡ | arXiv | 2026-06 | [GitHub](https://github.com/Tele-AI/TeleStyleV2)<br>![Stars](https://img.shields.io/github/stars/Tele-AI/TeleStyleV2.svg?style=social&label=Star) |
| [**Text-Driven Fusion for Infrared and Visible Images: Achieving Image Scene Adaptation on Hyperbolic Space**](https://icml.cc/virtual/2026/poster/62712) | ICML | 2026-06 | [GitHub](https://github.com/Shaoyun2023/TEDFusion)<br>![Stars](https://img.shields.io/github/stars/Shaoyun2023/TEDFusion.svg?style=social&label=Star) |
| [**Fusion in Your Way: Aligning Image Fusion with Heterogeneous Demands via Direct Preference Optimization**](https://openaccess.thecvf.com/content/CVPR2026/html/Su_Fusion_in_Your_Way_Aligning_Image_Fusion_with_Heterogeneous_Demands_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/suweijian1996/DPOFusion)<br>![Stars](https://img.shields.io/github/stars/suweijian1996/DPOFusion.svg?style=social&label=Star) |
| [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) | arXiv | 2026-05 | [GitHub](https://github.com/PolyU-VCLab/GGT-100K)<br>![Stars](https://img.shields.io/github/stars/PolyU-VCLab/GGT-100K.svg?style=social&label=Star) |
| [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) | arXiv | 2026-04 | [GitHub](https://github.com/yc-cui/LLaRS)<br>![Stars](https://img.shields.io/github/stars/yc-cui/LLaRS.svg?style=social&label=Star) |
| [**GenSmoke-GS: A Multi-Stage Method for Novel View Synthesis from Smoke-Degraded Images Using a Generative Model**](https://arxiv.org/abs/2604.03039) | arXiv · NTIRE report | 2026-04 | [GitHub](https://github.com/plbbl/GenSmoke-GS)<br>![Stars](https://img.shields.io/github/stars/plbbl/GenSmoke-GS.svg?style=social&label=Star) |
| [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) ‡ | arXiv | 2026-04 | [GitHub](https://github.com/KlingAIResearch/ATR)<br>![Stars](https://img.shields.io/github/stars/KlingAIResearch/ATR.svg?style=social&label=Star) |
| [**RIRF: Reasoning Image Restoration Framework**](https://arxiv.org/abs/2604.09511) | arXiv | 2026-04 | — |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://openalex.org/works/W7138055605) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38261) | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| [**Diff-MEF: Cross-Modal Diffusion Framework With Text Prompts and Semantic Perception for Multi-Exposure Image Fusion**](https://openalex.org/works/W7140125290) | [TIP](https://doi.org/10.1109/tip.2026.3674682) | 2026-03* | [GitHub](https://github.com/hanna-xu/Diff-MEF)<br>![Stars](https://img.shields.io/github/stars/hanna-xu/Diff-MEF.svg?style=social&label=Star) |
| [**Disentangled Textual Priors for Diffusion-based Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Disentangled_Textual_Priors_for_Diffusion-based_Image_Super-Resolution_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/JL6666JL/DTPSR)<br>![Stars](https://img.shields.io/github/stars/JL6666JL/DTPSR.svg?style=social&label=Star) |
| [**Empowering Semantic-Sensitive Underwater Image Enhancement with VLM**](https://arxiv.org/abs/2603.12773) | [AAAI](https://doi.org/10.1609/aaai.v40i5.37376) | 2026-03 | — |
| [**QUSR: Quality-Aware and Uncertainty-Guided Image Super-Resolution Diffusion Model**](https://arxiv.org/abs/2603.09125) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11463743) | 2026-03 | [GitHub](https://github.com/oTvTog/QUSR)<br>![Stars](https://img.shields.io/github/stars/oTvTog/QUSR.svg?style=social&label=Star) |
| [**Semantic Prior Embedding for Language-Guided Medical Image Reconstruction Quality Enhancement**](https://openalex.org/works/W7203998002) | [BIC](https://doi.org/10.1145/3809986.3810128) | 2026-03 | — |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://openalex.org/works/W7134931111) | [Signal Processing](https://doi.org/10.1016/j.sigpro.2026.110590) | 2026-03* | — |
| [**Adaptive Dynamic Dehazing via Instruction-Driven and Task-Feedback Closed-Loop Optimization for Diverse Downstream Task Adaptation**](https://arxiv.org/abs/2603.00542) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38287) | 2026-02 | [GitHub](https://github.com/songshuaitian/ADeT-Net)<br>![Stars](https://img.shields.io/github/stars/songshuaitian/ADeT-Net.svg?style=social&label=Star) |
| [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://arxiv.org/abs/2602.23890) | [TIP](https://doi.org/10.1109/tip.2026.3671639) | 2026-02 | [GitHub](https://github.com/nathan66666/DACESR) |
| [**Tiled Prompts: Overcoming Prompt Misguidance in Image and Video Super-Resolution**](https://eccv.ecva.net/virtual/2026/poster/4355) | ECCV | 2026-02 | [Project](https://bryanswkim.github.io/tiled-prompts/) |
| [**TEXTS-Diff: Texts-Aware Diffusion Model for Real-World Text Image Super-Resolution**](https://arxiv.org/abs/2601.17340) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11460382) | 2026-01 | — |

**2025**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**EditMGT: Unleashing Potentials of Masked Generative Transformers in Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Chow_EditMGT_Unleashing_Potentials_of_Masked_Generative_Transformers_in_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2025-12 | [GitHub](https://github.com/weichow23/EditMGT)<br>![Stars](https://img.shields.io/github/stars/weichow23/EditMGT.svg?style=social&label=Star) |
| [**FreeInpaint: Tuning-free Prompt Alignment and Visual Rationality Enhancement in Image Inpainting**](https://arxiv.org/abs/2512.21104) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i6.42420) | 2025-12 | [GitHub](https://github.com/CharlesGong12/FreeInpaint)<br>![Stars](https://img.shields.io/github/stars/CharlesGong12/FreeInpaint.svg?style=social&label=Star) |
| [**Multi-Grained Text-Guided Image Fusion for Multi-Exposure and Multi-Focus Scenarios**](https://openaccess.thecvf.com/content/WACV2026/html/Tang_Multi-Grained_Text-Guided_Image_Fusion_for_Multi-Exposure_and_Multi-Focus_Scenarios_WACV_2026_paper.html) | WACV | 2025-12 | — |
| [**Progressive Image Restoration via Text-Conditioned Video Generation**](https://arxiv.org/abs/2512.02273) | [ICNC](https://doi.org/10.1109/icnc68183.2026.11416844) | 2025-12 | — |
| [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) ‡ | arXiv | 2025-12 | [GitHub](https://github.com/Liuxinyv/ReViSE)<br>![Stars](https://img.shields.io/github/stars/Liuxinyv/ReViSE.svg?style=social&label=Star) |
| [**Towards Unified Semantic and Controllable Image Fusion: A Diffusion Transformer Approach**](https://arxiv.org/abs/2512.07170) | [TPAMI](https://doi.org/10.1109/tpami.2025.3642842) | 2025-12 | [GitHub](https://github.com/Henry-Lee-real/DiTFuse)<br>![Stars](https://img.shields.io/github/stars/Henry-Lee-real/DiTFuse.svg?style=social&label=Star) |
| [**Unified Diffusion Transformer for High-fidelity Text-Aware Image Restoration**](https://arxiv.org/abs/2512.08922) | arXiv | 2025-12 | [GitHub](https://github.com/cvlab-kaist/UniT)<br>![Stars](https://img.shields.io/github/stars/cvlab-kaist/UniT.svg?style=social&label=Star) |
| [**Vision-Language Model Guided Image Restoration**](https://arxiv.org/abs/2512.17292) | [IVC](https://doi.org/10.1016/j.imavis.2026.106091) | 2025-12 | — |
| [**Measurement-Constrained Sampling for Text-Prompted Blind Face Restoration**](https://arxiv.org/abs/2511.14213) | arXiv | 2025-11 | — |
| [**Mixture of Ranks with Degradation-Aware Routing for One-Step Real-World Image Super-Resolution**](https://arxiv.org/abs/2511.16024) | [AAAI](https://doi.org/10.1609/aaai.v40i6.42469) | 2025-11 | — |
| [**One-Step Diffusion Transformer for Controllable Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_One-Step_Diffusion_Transformer_for_Controllable_Real-World_Image_Super-Resolution_CVPR_2026_paper.html) · ODTSR | CVPR | 2025-11 | [GitHub](https://github.com/RedMediaTech/ODTSR) |
| [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) ‡ *restorer* | CVPR | 2025-11 | [GitHub](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Prompt-Based Consistent Video Colorization**](https://arxiv.org/abs/2511.22330) | [ICIAP](https://doi.org/10.1007/978-3-032-10185-3_43) | 2025-11 | — |
| [**Semantics and Content Matter: Towards Multi-Prior Hierarchical Mamba for Image Deraining**](https://arxiv.org/abs/2511.13113) | [AAAI](https://doi.org/10.1609/aaai.v40i14.38213) | 2025-11 | — |
| [**SRSplat: Feed-Forward Super-Resolution Gaussian Splatting from Sparse Multi-View Images**](https://arxiv.org/abs/2511.12040) | [AAAI](https://doi.org/10.1609/aaai.v40i6.42499) | 2025-11 | [GitHub](https://github.com/XinyuanHu66/SRSplat_Code)<br>![Stars](https://img.shields.io/github/stars/XinyuanHu66/SRSplat_Code.svg?style=social&label=Star) |
| [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) | arXiv | 2025-11 | [GitHub](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs) |
| [**Text-Guided Channel Perturbation and Pre-Trained Knowledge Integration for Unified Multi-Modality Image Fusion**](https://arxiv.org/abs/2511.12432) | [AAAI](https://doi.org/10.1609/aaai.v40i8.37581) | 2025-11 | [GitHub](https://github.com/ixilai/UP-Fusion)<br>![Stars](https://img.shields.io/github/stars/ixilai/UP-Fusion.svg?style=social&label=Star) |
| [**Text-Guided Semantic Alignment Network With Spatial-Frequency Interaction for Infrared-Visible Image Fusion Under Extreme Illumination**](https://openalex.org/works/W4416649690) | [TIP](https://doi.org/10.1109/tip.2025.3635048) | 2025-11* | [GitHub](https://github.com/WentaoLi-CV/TSANet)<br>![Stars](https://img.shields.io/github/stars/WentaoLi-CV/TSANet.svg?style=social&label=Star) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) ‡ | arXiv | 2025-11 | — |
| [**Dynamic VLM-Guided Negative Prompting for Diffusion Models**](https://ailab.kaist.ac.kr/papers/pdfs/NeurIPSWS2025.pdf) ‡ | NeurIPSW | 2025-10 | [GitHub](https://github.com/KAIST-AILab/VL-DNP)<br>![Stars](https://img.shields.io/github/stars/KAIST-AILab/VL-DNP.svg?style=social&label=Star) |
| [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://arxiv.org/abs/2510.13084) ‡ | [PR](https://doi.org/10.1016/j.patcog.2026.115113) | 2025-10 | [GitHub](https://github.com/yiiizuo/Edit-Your-Interest)<br>![Stars](https://img.shields.io/github/stars/yiiizuo/Edit-Your-Interest.svg?style=social&label=Star) |
| [**Extreme Blind Image Restoration via Prompt-Conditioned Information Bottleneck**](https://arxiv.org/abs/2510.00728) | arXiv | 2025-10 | — |
| [**GLYPH-SR: Can We Achieve Both High-Quality Image Super-Resolution and High-Fidelity Text Recovery via VLM-Guided Latent Diffusion Model?**](https://arxiv.org/abs/2510.26339) | arXiv | 2025-10 | — |
| [**Kontinuous Kontext: Continuous Strength Control for Instruction-based Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Parihar_Kontinuous_Kontext_Continuous_Strength_Control_for_Instruction-based_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2025-10 | [GitHub](https://github.com/snap-research/kontinuouskontext)<br>![Stars](https://img.shields.io/github/stars/snap-research/kontinuouskontext.svg?style=social&label=Star) |
| [**Learning an Image Editing Model without Image Editing Pairs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b4995cbd0b7f6a1a366ee65f9c4b02ac-Abstract-Conference.html) ‡ | ICLR | 2025-10 | [GitHub](https://github.com/nupurkmr9/npedit)<br>![Stars](https://img.shields.io/github/stars/nupurkmr9/npedit.svg?style=social&label=Star) |
| [**One Stone with Two Birds: A Null-Text-Null Frequency-Aware Diffusion Models for Text-Guided Image Inpainting**](https://neurips.cc/virtual/2025/poster/119863) ‡ | NeurIPS | 2025-10 | [GitHub](https://github.com/htyjers/NTN-Diff)<br>![Stars](https://img.shields.io/github/stars/htyjers/NTN-Diff.svg?style=social&label=Star) |
| [**SRSR: Enhancing Semantic Accuracy in Real-World Image Super-Resolution with Spatially Re-Focused Text-Conditioning**](https://neurips.cc/virtual/2025/poster/115714) | NeurIPS | 2025-10 | — |
| [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) | ICCV | 2025-10 | [GitHub](https://github.com/Roveer/Patch-Based-Adapter) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) ‡ | arXiv | 2025-09 | — |
| [**RIS-FUSION: Rethinking Text-Driven Infrared and Visible Image Fusion from the Perspective of Referring Image Segmentation**](https://arxiv.org/abs/2509.12710) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11460485) | 2025-09 | [GitHub](https://github.com/SijuMa2003/RIS-FUSION)<br>![Stars](https://img.shields.io/github/stars/SijuMa2003/RIS-FUSION.svg?style=social&label=Star) |
| [**SEER: Knowledge-driven semantic image restoration with vision-language diffusion alignment**](https://openalex.org/works/W7081978823) ‡ | [Knowledge-Based Systems](https://doi.org/10.1016/j.knosys.2025.114464) | 2025-09* | — |
| [**Token Painter: Training-Free Text-Guided Image Inpainting via Mask Autoregressive Models**](https://arxiv.org/abs/2509.23919) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i7.37456) | 2025-09 | [GitHub](https://github.com/longtaojiang/Token-Painter)<br>![Stars](https://img.shields.io/github/stars/longtaojiang/Token-Painter.svg?style=social&label=Star) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) ‡ | Journal of Multimedia Information System | 2025-09 | — |
| [**WaterCycleDiffusion: Visual–textual fusion empowered underwater image enhancement**](https://openalex.org/works/W4414077958) | [Information Fusion](https://doi.org/10.1016/j.inffus.2025.103693) | 2025-09* | — |
| [**Zero-Shot Image Super-Resolution Using Prompt-Driven Vision-Language Foundation Models Without Task-Specific Fine-Tuning**](https://www.researchsquare.com/article/rs-7346896/latest.pdf) | [SIVP](https://doi.org/10.1007/s11760-026-05140-9) | 2025-09 | — |
| [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://arxiv.org/abs/2508.16881) | [TIP](https://doi.org/10.1109/tip.2026.3690324) | 2025-08 | [GitHub](https://github.com/Feecuin/AWM-Fuse)<br>![Stars](https://img.shields.io/github/stars/Feecuin/AWM-Fuse.svg?style=social&label=Star) |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) | arXiv | 2025-08 | — |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) | IJCAI | 2025-08 | — |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) | arXiv | 2025-08 | — |
| [**RDDM: Practicing RAW Domain Diffusion Model for Real-world Image Restoration**](https://arxiv.org/abs/2508.19154) | arXiv | 2025-08 | [Project](https://github.com/YanCHEN-fr/RDDM) |
| [**Visual Autoregressive Modeling for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8a0501a7e57e3669849e0ecf6f1a6295-Abstract-Conference.html) ‡ | ICLR | 2025-08 | [GitHub](https://github.com/HiDream-ai/VAREdit)<br>![Stars](https://img.shields.io/github/stars/HiDream-ai/VAREdit.svg?style=social&label=Star) |
| [**A single image deraining algorithm guided by text generation based on depth information conditions**](https://openalex.org/works/W4411992006) | [ASOC](https://doi.org/10.1016/j.asoc.2025.113506) | 2025-07* | [Project](https://github.com/CV-Rookie/A-single-image-deraining-algorithm-guided-by-text-generation-based-on-depth-information-conditions) |
| [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://openaccess.thecvf.com/content/CVPR2026F/html/Sun_Adapting_Large_VLMs_with_Iterative_and_Manual_Instructions_for_Generative_CVPRF_2026_paper.html) · VLM-IMI | CVPR Findings | 2025-07 | [GitHub](https://github.com/sunxiaoran01/VLM-IMI)<br>![Stars](https://img.shields.io/github/stars/sunxiaoran01/VLM-IMI.svg?style=social&label=Star) |
| [**Enhancing infrared-visible image fusion via text-guided adaptive feature integration**](https://www.researchsquare.com/article/rs-6809147/latest.pdf) | [Multimedia Systems](https://doi.org/10.1007/s00530-025-02069-w) | 2025-07 | [GitHub](https://github.com/VCMHE/TGAF)<br>![Stars](https://img.shields.io/github/stars/VCMHE/TGAF.svg?style=social&label=Star) |
| [**Fine-structure Preserved Real-world Image Super-resolution via Transfer VAE Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Yi_Fine-structure_Preserved_Real-world_Image_Super-resolution_via_Transfer_VAE_Training_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/Joyies/TVT)<br>![Stars](https://img.shields.io/github/stars/Joyies/TVT.svg?style=social&label=Star) |
| [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/wangsen99/GEFU)<br>![Stars](https://img.shields.io/github/stars/wangsen99/GEFU.svg?style=social&label=Star) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) | WACV | 2025-07 | — |
| [**Harnessing Diffusion-Yielded Score Priors for Image Restoration**](https://arxiv.org/abs/2507.20590) | [TOG](https://doi.org/10.1145/3763346) | 2025-07 | [GitHub](https://github.com/XPixelGroup/HYPIR)<br>![Stars](https://img.shields.io/github/stars/XPixelGroup/HYPIR.svg?style=social&label=Star) |
| [**LD-RPS: Zero-Shot Unified Image Restoration via Latent Diffusion Recurrent Posterior Sampling**](https://openaccess.thecvf.com/content/ICCV2025/html/Li_LD-RPS_Zero-Shot_Unified_Image_Restoration_via_Latent_Diffusion_Recurrent_Posterior_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/huaqlili/LD-RPS)<br>![Stars](https://img.shields.io/github/stars/huaqlili/LD-RPS.svg?style=social&label=Star) |
| [**LLaVA-based semantic feature modulation diffusion model for underwater image enhancement**](https://openalex.org/works/W4412724368) | [Information Fusion](https://doi.org/10.1016/j.inffus.2025.103566) | 2025-07* | — |
| [**UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html) | CVPR | 2025-07 | — |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) *restorer* | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1) |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://openalex.org/works/W4411631837) | [ICMR](https://doi.org/10.1145/3731715.3733439) | 2025-06 | — |
| [**Taming Stable Diffusion for Computed Tomography Blind Super-Resolution**](https://arxiv.org/abs/2506.11496) | [MICCAI WS](https://doi.org/10.1007/978-3-032-07845-2_7) | 2025-06 | — |
| [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) | ICLR | 2025-06 | [GitHub](https://github.com/cvlab-kaist/TAIR)<br>![Stars](https://img.shields.io/github/stars/cvlab-kaist/TAIR.svg?style=social&label=Star) |
| [**Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html) · TADiSR | NeurIPS | 2025-06 | [GitHub](https://github.com/mingcv/TADiSR) |
| [**Textual Semantic Guidance for Infrared and Visible Image Fusion**](https://www.ejournal.org.cn/en/article/doi/10.12263/DZXB.20250906/) | Acta Electronica Sinica | 2025-06 | — |
| [**Vision-Language Model Priors-Driven State Space Model for Infrared-Visible Image Fusion**](https://openalex.org/works/W4411143109) | [SPL](https://doi.org/10.1109/lsp.2025.3578250) | 2025-06 | — |
| [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) | NeurIPS | 2025-05 | [GitHub](https://github.com/bryanswkim/Chain-of-Zoom) |
| [**EAM: Enhancing Anything with Diffusion Transformers for Blind Super-Resolution**](https://arxiv.org/abs/2505.05209) | arXiv | 2025-05 | — |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) ‡ | arXiv | 2025-05 | — |
| [**One-step diffusion for real-world image super-resolution via degradation removal and text prompts**](https://openalex.org/works/W4413581770) | [Image and Vision Computing](https://doi.org/10.1016/j.imavis.2025.105699) | 2025-05 | — |
| [**TextSR: Diffusion Super-Resolution with Multilingual OCR Guidance**](https://arxiv.org/abs/2505.23119) | arXiv | 2025-05 | — |
| [**CTD-inpainting: Towards the Coherence of Text-driven Inpainting with Blended Diffusion**](https://openalex.org/works/W4409661833) | [Information Fusion](https://doi.org/10.1016/j.inffus.2025.103163) | 2025-04* | — |
| [**Distilling Textual Priors From LLM to Efficient Image Fusion**](https://arxiv.org/abs/2504.07029) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3626414) | 2025-04 | [GitHub](https://github.com/Zirconium233/DTPF)<br>![Stars](https://img.shields.io/github/stars/Zirconium233/DTPF.svg?style=social&label=Star) |
| [**DreamFuse: Adaptive Image Fusion with Diffusion Transformer**](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_DreamFuse_Adaptive_Image_Fusion_with_Diffusion_Transformer_ICCV_2025_paper.html) | ICCV | 2025-04 | [GitHub](https://github.com/LL3RD/DreamFuse-Code)<br>![Stars](https://img.shields.io/github/stars/LL3RD/DreamFuse-Code.svg?style=social&label=Star) |
| [**DSPO: Direct Semantic Preference Optimization for Real-World Image Super-Resolution**](https://arxiv.org/abs/2504.15176) | [ACM MM](https://doi.org/10.1145/3767308.3835421) | 2025-04 | — |
| [**Dual Prompting Image Restoration with Diffusion Transformers**](https://openaccess.thecvf.com/content/CVPR2025/html/Kong_Dual_Prompting_Image_Restoration_with_Diffusion_Transformers_CVPR_2025_paper.html) | CVPR | 2025-04 | [GitHub](https://github.com/kongdehong/DPIR)<br>![Stars](https://img.shields.io/github/stars/kongdehong/DPIR.svg?style=social&label=Star) |
| [**Enabling Instructional Image Editing with In-Context Generation in Large Scale Diffusion Transformer**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb7b55efe349d67ff3ac244aa1ae49d7-Abstract-Conference.html) ‡ | NeurIPS | 2025-04 | [GitHub](https://github.com/River-Zhang/ICEdit)<br>![Stars](https://img.shields.io/github/stars/River-Zhang/ICEdit.svg?style=social&label=Star) |
| [**Lumina-OmniLV: A Unified Multimodal Framework for General Low-Level Vision**](https://arxiv.org/abs/2504.04903) | [ECCV](https://doi.org/10.1007/978-3-032-37041-9_22) | 2025-04 | [GitHub](https://github.com/Andrew0613/Lumina-Omnilv)<br>![Stars](https://img.shields.io/github/stars/Andrew0613/Lumina-Omnilv.svg?style=social&label=Star) |
| [**TextSplat: Text-Guided Semantic Fusion for Generalizable Gaussian Splatting**](https://arxiv.org/abs/2504.09588) | [ACM MM](https://doi.org/10.1145/3746027.3755516) | 2025-04 | — |
| [**Why Compress What You Can Generate? When GPT-4o Generation Ushers in Image Compression Fields**](https://openaccess.thecvf.com/content/ICCV2025W/DRL4Real/html/Gao_Why_Compress_What_You_Can_Generate_When_GPT-4o_Generation_Ushers_ICCVW_2025_paper.html) ‡ | ICCVW | 2025-04 | — |
| [**Exploiting Diffusion Prior for Real-World Image Dehazing with Unpaired Training**](https://arxiv.org/abs/2503.15017) | [AAAI](https://doi.org/10.1609/aaai.v39i4.32469) | 2025-03 | [GitHub](https://github.com/ywxjm/Diff-Dehazer)<br>![Stars](https://img.shields.io/github/stars/ywxjm/Diff-Dehazer.svg?style=social&label=Star) |
| [**GenDR: Lighten Generative Detail Restoration**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/061d5d1b7d97117764f205d4e038f9eb-Abstract-Conference.html) | ICLR | 2025-03 | [Project](https://github.com/icandle/GenDR) |
| [**Instruct-CLIP: Improving Instruction-Guided Image Editing with Automated Data Refinement Using Contrastive Learning**](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Instruct-CLIP_Improving_Instruction-Guided_Image_Editing_with_Automated_Data_Refinement_Using_CVPR_2025_paper.html) ‡ | CVPR | 2025-03 | [GitHub](https://github.com/SherryXTChen/Instruct-CLIP)<br>![Stars](https://img.shields.io/github/stars/SherryXTChen/Instruct-CLIP.svg?style=social&label=Star) |
| [**Language-Depth Navigated Thermal and Visible Image Fusion**](https://arxiv.org/abs/2503.08676) | arXiv | 2025-03 | — |
| [**MegaSR: Mining Customized Semantics and Expressive Guidance for Real-World Image Super-Resolution**](https://arxiv.org/abs/2503.08096) | arXiv | 2025-03 | [Project](https://github.com/striveAgain/MegaSR) |
| [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://openalex.org/works/W4408518531) · MTG-Fusion | [IJCV](https://doi.org/10.1007/s11263-025-02409-3) | 2025-03 | [GitHub](https://github.com/zhaolb4080/MTG-Fusion)<br>![Stars](https://img.shields.io/github/stars/zhaolb4080/MTG-Fusion.svg?style=social&label=Star) |
| [**Patient-Level Anatomy Meets Scanning-Level Physics: Personalized Federated Low-Dose CT Denoising Empowered by Large Language Model**](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Patient-Level_Anatomy_Meets_Scanning-Level_Physics_Personalized_Federated_Low-Dose_CT_Denoising_CVPR_2025_paper.html) | CVPR | 2025-03 | [GitHub](https://github.com/Zi-YuanYang/SCAN-PhysFed)<br>![Stars](https://img.shields.io/github/stars/Zi-YuanYang/SCAN-PhysFed.svg?style=social&label=Star) |
| [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) · PURE *restorer* | ICCV | 2025-03 | [GitHub](https://github.com/nonwhy/PURE) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://openalex.org/works/W4408351905) | [ICASSP](https://doi.org/10.1109/icassp49660.2025.10889309) | 2025-03 | — |
| [**The Power of Context: How Multimodality Improves Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Mei_The_Power_of_Context_How_Multimodality_Improves_Image_Super-Resolution_CVPR_2025_paper.html) | CVPR | 2025-03 | [Project](https://mmsr.kfmei.com/) |
| [**Coarse-to-fine text injecting for realistic image super-resolution**](https://openalex.org/works/W4407099745) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2025.129591) | 2025-02* | — |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) | arXiv | 2025-02 | — |
| [**Natural Language Supervision for Low-light Image Enhancement**](https://arxiv.org/abs/2501.06546) | arXiv | 2025-01 | — |
| [**RamIR: Reasoning and action prompting with Mamba for all-in-one image restoration**](https://openalex.org/works/W4406039833) | [Applied Intelligence](https://doi.org/10.1007/s10489-024-06226-y) | 2025-01 | — |

**2024 and earlier**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) | arXiv | 2024-12 | — |
| [**BrushEdit: All-In-One Image Inpainting and Editing**](https://arxiv.org/abs/2412.10316) ‡ | [TPAMI](https://doi.org/10.1109/tpami.2026.3695011) | 2024-12 | [GitHub](https://github.com/TencentARC/BrushEdit)<br>![Stars](https://img.shields.io/github/stars/TencentARC/BrushEdit.svg?style=social&label=Star) |
| [**CLIP-SR: Collaborative Linguistic and Image Processing for Super-Resolution**](https://arxiv.org/abs/2412.11609) | [TMM](https://doi.org/10.1109/tmm.2025.3618555) | 2024-12 | [GitHub](https://github.com/hengliusky/CLIP-SR)<br>![Stars](https://img.shields.io/github/stars/hengliusky/CLIP-SR.svg?style=social&label=Star) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) | arXiv | 2024-12 | — |
| [**RAP-SR: RestorAtion Prior Enhancement in Diffusion Models for Realistic Image Super-Resolution**](https://arxiv.org/abs/2412.07149) *secondary* | [AAAI](https://doi.org/10.1609/aaai.v39i7.32832) | 2024-12 | [GitHub](https://github.com/W-JG/RAP-SR)<br>![Stars](https://img.shields.io/github/stars/W-JG/RAP-SR.svg?style=social&label=Star) |
| [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://www.researchsquare.com/article/rs-5715761/latest.pdf) | [TVC](https://doi.org/10.1007/s00371-026-04362-9) | 2024-12 | [GitHub](https://github.com/QianfengY/TVI-Derain) |
| [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) | ICLR | 2024-12 | [GitHub](https://github.com/mrluin/UniRestorer) |
| [**Universal Video Face Restoration Method Based on Vision-Language Model**](https://proceedings.mlr.press/v260/xu25a.html) | ACML | 2024-12 | — |
| [**AnyEdit: Mastering Unified High-Quality Image Editing for Any Idea**](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_AnyEdit_Mastering_Unified_High-Quality_Image_Editing_for_Any_Idea_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/ZJU4EmbodiedAI/AnyEdit)<br>![Stars](https://img.shields.io/github/stars/ZJU4EmbodiedAI/AnyEdit.svg?style=social&label=Star) |
| [**FreeCond: Free Lunch in the Input Conditions of Text-Guided Inpainting**](https://openaccess.thecvf.com/content/WACV2026/html/Hsiao_FreeCond_Free_Lunch_in_the_Input_Conditions_of_Text-Guided_Inpainting_WACV_2026_paper.html) ‡ | WACV | 2024-11 | [GitHub](https://github.com/basiclab/FreeCond)<br>![Stars](https://img.shields.io/github/stars/basiclab/FreeCond.svg?style=social&label=Star) |
| [**HoliSDiP: Image Super-Resolution via Holistic Semantics and Diffusion Prior**](https://arxiv.org/abs/2411.18662) | arXiv | 2024-11 | [GitHub](https://github.com/liyuantsao/HoliSDiP)<br>![Stars](https://img.shields.io/github/stars/liyuantsao/HoliSDiP.svg?style=social&label=Star) |
| [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://arxiv.org/abs/2411.19050) | [WACV](https://doi.org/10.1109/wacv61041.2025.00592) | 2024-11 | [GitHub](https://github.com/cilabuniba/i-dream-my-painting)<br>![Stars](https://img.shields.io/github/stars/cilabuniba/i-dream-my-painting.svg?style=social&label=Star) |
| [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://arxiv.org/abs/2411.09449) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i6.32651) | 2024-11 | [GitHub](https://github.com/speedster01mct/Image-Regeneration)<br>![Stars](https://img.shields.io/github/stars/speedster01mct/Image-Regeneration.svg?style=social&label=Star) |
| [**LLV-FSR: Exploiting Large Language-Vision Prior for Face Super-resolution**](https://arxiv.org/abs/2411.09293) | arXiv | 2024-11 | [Project](https://github.com/wcy-cs/LLV-FSR) |
| [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/robbyant-research/MagicQuill) |
| [**Multi-modal degradation feature learning for unified image restoration based on contrastive learning**](https://openalex.org/works/W4404635286) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2024.128955) | 2024-11* | — |
| [**TSD-SR: One-Step Diffusion with Target Score Distillation for Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Dong_TSD-SR_One-Step_Diffusion_with_Target_Score_Distillation_for_Real-World_Image_CVPR_2025_paper.html) | CVPR | 2024-11 | [GitHub](https://github.com/Microtreei/TSD-SR)<br>![Stars](https://img.shields.io/github/stars/Microtreei/TSD-SR.svg?style=social&label=Star) |
| [**DreamClear: High-Capacity Real-World Image Restoration with Privacy-Safe Dataset Curation**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6452474601429509f3035dc81c233226-Abstract-Conference.html) | NeurIPS | 2024-10 | [GitHub](https://github.com/shallowdream204/DreamClear)<br>![Stars](https://img.shields.io/github/stars/shallowdream204/DreamClear.svg?style=social&label=Star) |
| [**InstantIR: Blind Image Restoration with Instant Generative Reference**](https://arxiv.org/abs/2410.06551) | arXiv | 2024-10 | [GitHub](https://github.com/instantX-research/InstantIR)<br>![Stars](https://img.shields.io/github/stars/instantX-research/InstantIR.svg?style=social&label=Star) |
| [**L-C4: Language-based video colorization for creative and consistent color**](https://arxiv.org/abs/2410.04972) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2025.132199) | 2024-10 | — |
| [**Overcoming False Illusions in Real-World Face Restoration with Multi-Modal Guided Diffusion Model**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ded9f389a6f9fd1ef6151bac4e7a04a-Abstract-Conference.html) | ICLR | 2024-10 | [Project](https://github.com/KD-TAO/MGFR) |
| [**Range-Null Latent Prior-guided Consistency Model for Low Light Image Enhancement**](https://lacuna.tiptreesystems.com/work/range-null-latent-prior-guided-consistency-model-for-low-light-image-enhancement/wrk_a64ac6a4847f7abacb71085e79b9afd7) | [OpenReview (withdrawn)](https://openreview.net/forum?id=Y8i3rF4Umc) | 2024-10 | — |
| [**Improving Text-guided Object Inpainting with Semantic Pre-inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6251_ECCV_2024_paper.php) ‡ | ECCV | 2024-09 | [GitHub](https://github.com/Nnn-s/CATdiffusion)<br>![Stars](https://img.shields.io/github/stars/Nnn-s/CATdiffusion.svg?style=social&label=Star) |
| [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) · WResVLM *secondary* | ECCV | 2024-09 | [GitHub](https://github.com/jiaqixuac/WResVLM) |
| [**DAFT-GAN: Dual Affine Transformation Generative Adversarial Network for Text-Guided Image Inpainting**](https://arxiv.org/abs/2408.04962) | [ACM MM](https://doi.org/10.1145/3664647.3681662) | 2024-08 | [GitHub](https://github.com/hwidong-kim/DAFT-GAN)<br>![Stars](https://img.shields.io/github/stars/hwidong-kim/DAFT-GAN.svg?style=social&label=Star) |
| [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) ‡ | arXiv · CVPRW report | 2024-07 | [GitHub](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing)<br>![Stars](https://img.shields.io/github/stars/TencentARC/BrushNet.svg?style=social&label=Star) |
| [**LaSe-E2V: Towards Language-guided Semantic-aware Event-to-Video Reconstruction**](https://neurips.cc/virtual/2024/poster/96723) | NeurIPS | 2024-07 | [Project](https://vlislab22.github.io/LaSe-E2V/) |
| [**SSP-IR: Semantic and Structure Priors for Diffusion-based Realistic Image Restoration**](https://arxiv.org/abs/2407.03635) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3538772) | 2024-07 | [GitHub](https://github.com/zyhrainbow/SSP-IR)<br>![Stars](https://img.shields.io/github/stars/zyhrainbow/SSP-IR.svg?style=social&label=Star) |
| [**Training-Free Large Model Priors for Multiple-in-One Image Restoration**](https://arxiv.org/abs/2407.13181) | arXiv | 2024-07 | — |
| [**Bimodal text-guided image restoration algorithm**](https://openalex.org/works/W4404479483) ‡ | [ICCIR](https://doi.org/10.1145/3687488.3687551) | 2024-06 | — |
| [**DaLPSR: Leverage Degradation-Aligned Language Prompt for Real-World Image Super-Resolution**](https://arxiv.org/abs/2406.16477) | [IVC](https://doi.org/10.1016/j.imavis.2026.105978) | 2024-06 | [GitHub](https://github.com/puppy210/DaLPSR)<br>![Stars](https://img.shields.io/github/stars/puppy210/DaLPSR.svg?style=social&label=Star) |
| [**One-Step Effective Diffusion Network for Real-World Image Super-Resolution**](https://neurips.cc/virtual/2024/poster/95036) | NeurIPS | 2024-06 | [GitHub](https://github.com/cswry/OSEDiff)<br>![Stars](https://img.shields.io/github/stars/cswry/OSEDiff.svg?style=social&label=Star) |
| [**Universal Image Restoration with Text Prompt Diffusion**](https://mdpi-res.com/d_attachment/sensors/sensors-24-03917/article_deploy/sensors-24-03917.pdf) | Sensors | 2024-06 | — |
| [**PromptFix: You Prompt and We Fix the Photo**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/468c9ec4215e05b6488ac307d377662e-Abstract-Conference.html) | NeurIPS | 2024-05 | [GitHub](https://github.com/yeates/PromptFix)<br>![Stars](https://img.shields.io/github/stars/yeates/PromptFix.svg?style=social&label=Star) |
| [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://arxiv.org/abs/2404.18598) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i7.32797) | 2024-04 | [GitHub](https://github.com/Sealical/anywhere-multi-agent)<br>![Stars](https://img.shields.io/github/stars/Sealical/anywhere-multi-agent.svg?style=social&label=Star) |
| [**DiffBody: Human Body Image Restoration with Generative Diffusion Prior**](https://arxiv.org/abs/2404.03642) | [ICCP](https://doi.org/10.1109/iccp64821.2025.11143829) | 2024-04 | [GitHub](https://github.com/yimingz1218/DiffBody)<br>![Stars](https://img.shields.io/github/stars/yimingz1218/DiffBody.svg?style=social&label=Star) |
| [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) ‡ | CVPR | 2024-04 | [Data](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3014_ECCV_2024_paper.php) ‡ | ECCV | 2024-03 | [GitHub](https://github.com/TencentARC/BrushNet)<br>![Stars](https://img.shields.io/github/stars/TencentARC/BrushNet.svg?style=social&label=Star) |
| [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://arxiv.org/abs/2403.12035) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i10.33203) | 2024-03 | [GitHub](https://github.com/zibojia/COCOCO)<br>![Stars](https://img.shields.io/github/stars/zibojia/COCOCO.svg?style=social&label=Star) |
| [**ESTGN: Enhanced Self-Mined Text Guided Super-Resolution Network for Superior Image Super Resolution**](https://openalex.org/works/W4392908954) ‡ | [ICASSP](https://doi.org/10.1109/icassp48485.2024.10448088) | 2024-03 | — |
| [**GaussCtrl: Multi-View Consistent Text-Driven 3D Gaussian Splatting Editing**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2153_ECCV_2024_paper.php) ‡ | ECCV | 2024-03 | [GitHub](https://github.com/ActiveVisionLab/gaussctrl)<br>![Stars](https://img.shields.io/github/stars/ActiveVisionLab/gaussctrl.svg?style=social&label=Star) |
| [**MMGInpainting: Multi-Modality Guided Image Inpainting Based on Diffusion Models**](https://openalex.org/works/W4393253100) | [TMM](https://doi.org/10.1109/tmm.2024.3382484) | 2024-03 | [GitHub](https://github.com/skipper-zc/MMGInpainting)<br>![Stars](https://img.shields.io/github/stars/skipper-zc/MMGInpainting.svg?style=social&label=Star) |
| [**Text-guided Explorable Image Super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Gandikota_Text-guided_Explorable_Image_Super-resolution_CVPR_2024_paper.html) | CVPR | 2024-03 | [GitHub](https://github.com/KVGandikota/Text-guidedSR)<br>![Stars](https://img.shields.io/github/stars/KVGandikota/Text-guidedSR.svg?style=social&label=Star) |
| [**XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1755_ECCV_2024_paper.php) | ECCV | 2024-03 | [GitHub](https://github.com/quyp2000/XPSR)<br>![Stars](https://img.shields.io/github/stars/quyp2000/XPSR.svg?style=social&label=Star) |
| [**Control Color: Multimodal Diffusion-Based Interactive Image Colorization**](https://arxiv.org/abs/2402.10855) | [IJCV](https://doi.org/10.1007/s11263-025-02549-6) | 2024-02 | [GitHub](https://github.com/ZhexinLiang/Control-Color)<br>![Stars](https://img.shields.io/github/stars/ZhexinLiang/Control-Color.svg?style=social&label=Star) |
| [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) · FILM | ICML | 2024-02 | [GitHub](https://github.com/Zhaozixiang1228/IF-FILM)<br>![Stars](https://img.shields.io/github/stars/Zhaozixiang1228/IF-FILM.svg?style=social&label=Star) |
| [**Controllable Text-to-Image Synthesis for Multi-Modality MR Images**](https://openaccess.thecvf.com/content/WACV2024/html/Kim_Controllable_Text-to-Image_Synthesis_for_Multi-Modality_MR_Images_WACV_2024_paper.html) ‡ | WACV | 2024-01 | — |
| [**Scaling Up to Excellence: Practicing Model Scaling for Photo-Realistic Image Restoration In the Wild**](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_Scaling_Up_to_Excellence_Practicing_Model_Scaling_for_Photo-Realistic_Image_CVPR_2024_paper.html) · SUPIR | CVPR | 2024-01 | [GitHub](https://github.com/Fanghua-Yu/SUPIR)<br>![Stars](https://img.shields.io/github/stars/Fanghua-Yu/SUPIR.svg?style=social&label=Star) |
| [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) | ECCV | 2023-12 | [GitHub](https://github.com/open-mmlab/PowerPaint) |
| [**Diffusing Colors: Image Colorization with Text Guided Diffusion**](https://arxiv.org/abs/2312.04145) | [SIGGRAPH Asia](https://doi.org/10.1145/3610548.3618180) | 2023-12 | — |
| [**DreamInpainter: Text-Guided Subject-Driven Image Inpainting with Diffusion Models**](https://arxiv.org/abs/2312.03771) ‡ | arXiv | 2023-12 | — |
| [**From Text to Pixels: A Context-Aware Semantic Synergy Solution for Infrared and Visible Image Fusion**](https://arxiv.org/abs/2401.00421) | arXiv | 2023-12 | — |
| [**HD-Painter: High-Resolution and Prompt-Faithful Text-Guided Image Inpainting with Diffusion Models**](https://iclr.cc/virtual/2025/poster/30867) ‡ | ICLR | 2023-12 | [GitHub](https://github.com/Picsart-AI-Research/HD-Painter)<br>![Stars](https://img.shields.io/github/stars/Picsart-AI-Research/HD-Painter.svg?style=social&label=Star) |
| [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](https://arxiv.org/abs/2312.01771) | [TMLR](https://openreview.net/forum?id=qBTgnk2HAf) | 2023-12 | [GitHub](https://github.com/xvjiarui/IMProv)<br>![Stars](https://img.shields.io/github/stars/xvjiarui/IMProv.svg?style=social&label=Star) |
| [**SPIRE: Semantic Prompt-Driven Image Restoration**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5700_ECCV_2024_paper.php) | ECCV | 2023-12 | [Project](https://chenyangqiqi.github.io/tip) |
| [**Tell me what you see: Text-guided real-world image denoising**](https://arxiv.org/abs/2312.10191) | [IEEE OJSP](https://doi.org/10.1109/ojsp.2025.3588715) | 2023-12 | [GitHub](https://github.com/ErezYosef/Tell-Me-What-You-See)<br>![Stars](https://img.shields.io/github/stars/ErezYosef/Tell-Me-What-You-See.svg?style=social&label=Star) |
| [**TextFusion: Unveiling the power of textual semantics for controllable image fusion**](https://arxiv.org/abs/2312.14209) | [Information Fusion](https://doi.org/10.1016/j.inffus.2024.102790) | 2023-12 | [GitHub](https://github.com/AWCXV/TextFusion)<br>![Stars](https://img.shields.io/github/stars/AWCXV/TextFusion.svg?style=social&label=Star) |
| [**Upscale-A-Video: Temporal-Consistent Diffusion Model for Real-World Video Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhou_Upscale-A-Video_Temporal-Consistent_Diffusion_Model_for_Real-World_Video_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-12 | [GitHub](https://github.com/sczhou/Upscale-A-Video)<br>![Stars](https://img.shields.io/github/stars/sczhou/Upscale-A-Video.svg?style=social&label=Star) |
| [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) ‡ | ECCV | 2023-11 | [GitHub](https://github.com/JIA-Lab-research/LLMGA) |
| [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/cswry/SeeSR) |
| [**Uni-paint: A Unified Framework for Multimodal Image Inpainting with Pretrained Diffusion Model**](https://arxiv.org/abs/2310.07222) | [ACM MM](https://doi.org/10.1145/3581783.3612200) | 2023-10 | [GitHub](https://github.com/ysy31415/unipaint)<br>![Stars](https://img.shields.io/github/stars/ysy31415/unipaint.svg?style=social&label=Star) |
| [**DiffBIR: Toward Blind Image Restoration with Generative Diffusion Prior**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7690_ECCV_2024_paper.php) | ECCV | 2023-08 | [GitHub](https://github.com/XPixelGroup/DiffBIR)<br>![Stars](https://img.shields.io/github/stars/XPixelGroup/DiffBIR.svg?style=social&label=Star) |
| [**DiffColor: Toward High Fidelity Text-Guided Image Colorization with Diffusion Models**](https://arxiv.org/abs/2308.01655) | arXiv | 2023-08 | — |
| [**Pixel-Aware Stable Diffusion for Realistic Image Super-Resolution and Personalized Stylization**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1705_ECCV_2024_paper.php) · PASD | ECCV | 2023-08 | [GitHub](https://github.com/yangxy/PASD)<br>![Stars](https://img.shields.io/github/stars/yangxy/PASD.svg?style=social&label=Star) |
| [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://arxiv.org/abs/2307.11932) | [ICRA](https://doi.org/10.1109/icra57147.2024.10611694) | 2023-07 | [GitHub](https://github.com/submagr/RIC)<br>![Stars](https://img.shields.io/github/stars/submagr/RIC.svg?style=social&label=Star) |
| [**ColorDiffuser: Video Colorization with Pretrained Text-to-Image Diffusion Models**](https://arxiv.org/abs/2306.01732) | [ACM MM](https://doi.org/10.1145/3746027.3755761) | 2023-06 | [Project](https://colordiffuser.github.io/) |
| [**L-CoIns: Language-Based Colorization With Instance Awareness**](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_L-CoIns_Language-Based_Colorization_With_Instance_Awareness_CVPR_2023_paper.html) | CVPR | 2023-06 | [GitHub](https://github.com/changzheng123/L-CoIns)<br>![Stars](https://img.shields.io/github/stars/changzheng123/L-CoIns.svg?style=social&label=Star) |
| [**L-CAD: Language-based Colorization with Any-level Descriptions using Diffusion Priors**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f3bfbd65743e60c685a3845bd61ce15f-Abstract-Conference.html) | NeurIPS | 2023-05 | [GitHub](https://github.com/changzheng123/L-CAD)<br>![Stars](https://img.shields.io/github/stars/changzheng123/L-CAD.svg?style=social&label=Star) |
| [**MMC: Multi-modal colorization of images using textual description**](https://arxiv.org/abs/2304.11993) | [SIVP](https://doi.org/10.1007/s11760-024-03650-y) | 2023-04 | — |
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) ‡ | EMNLP | 2023-03 | — |
| [**Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions**](https://openaccess.thecvf.com/content/ICCV2023/html/Haque_Instruct-NeRF2NeRF_Editing_3D_Scenes_with_Instructions_ICCV_2023_paper.html) ‡ | ICCV | 2023-03 | [GitHub](https://github.com/ayaanzhaque/instruct-nerf2nerf)<br>![Stars](https://img.shields.io/github/stars/ayaanzhaque/instruct-nerf2nerf.svg?style=social&label=Star) |
| [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://arxiv.org/abs/2302.14736) | [TVCG](https://doi.org/10.1109/TVCG.2025.3550844) | 2023-02 | [GitHub](https://github.com/yunpeng1998/TextIR)<br>![Stars](https://img.shields.io/github/stars/yunpeng1998/TextIR.svg?style=social&label=Star) |
| [**Improving Cross-modal Alignment for Text-Guided Image Inpainting**](https://aclanthology.org/2023.eacl-main.250/) | EACL | 2023-01 | — |
| [**Imagen Editor and EditBench: Advancing and Evaluating Text-Guided Image Inpainting**](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Imagen_Editor_and_EditBench_Advancing_and_Evaluating_Text-Guided_Image_Inpainting_CVPR_2023_paper.html) ‡ | CVPR | 2022-12 | — |
| [**SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_SmartBrush_Text_and_Shape_Guided_Object_Inpainting_With_Diffusion_Model_CVPR_2023_paper.html) ‡ | CVPR | 2022-12 | — |
| [**Text-Guided Mask-Free Local Image Retouching**](https://arxiv.org/abs/2212.07603) | [ICME](https://doi.org/10.1109/icme55011.2023.00473) | 2022-12 | [GitHub](https://github.com/ZerunLiu/Text-Guided-Mask-Free-Local-Image-Retouching)<br>![Stars](https://img.shields.io/github/stars/ZerunLiu/Text-Guided-Mask-Free-Local-Image-Retouching.svg?style=social&label=Star) |
| [**InstructPix2Pix: Learning to Follow Image Editing Instructions**](https://openaccess.thecvf.com/content/CVPR2023/html/Brooks_InstructPix2Pix_Learning_To_Follow_Image_Editing_Instructions_CVPR_2023_paper.html) ‡ | CVPR | 2022-11 | [GitHub](https://github.com/timothybrooks/instruct-pix2pix)<br>![Stars](https://img.shields.io/github/stars/timothybrooks/instruct-pix2pix.svg?style=social&label=Star) |
| [**UniColor: A Unified Framework for Multi-Modal Colorization with Transformer**](https://arxiv.org/abs/2209.11223) | [TOG](https://doi.org/10.1145/3550454.3555471) | 2022-09 | [GitHub](https://github.com/luckyhzt/unicolor)<br>![Stars](https://img.shields.io/github/stars/luckyhzt/unicolor.svg?style=social&label=Star) |
| [**TIC: text-guided image colorization using conditional generative model**](https://arxiv.org/abs/2208.02843) | [Multimedia Tools and Applications](https://doi.org/10.1007/s11042-023-15330-z) | 2022-08 | — |
| [**Rethinking Super-Resolution as Text-Guided Details Generation**](https://arxiv.org/abs/2207.06604) | [ACM MM](https://doi.org/10.1145/3503161.3547951) | 2022-07 | [GitHub](https://github.com/cxm12/TGSR)<br>![Stars](https://img.shields.io/github/stars/cxm12/TGSR.svg?style=social&label=Star) |
| [**NÜWA-LIP: Language-guided Image Inpainting with Defect-free VQGAN**](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_NUWA-LIP_Language-Guided_Image_Inpainting_With_Defect-Free_VQGAN_CVPR_2023_paper.html) *restorer* | CVPR | 2022-02 | — |
| [**Text-Guided Neural Image Inpainting**](https://arxiv.org/abs/2004.03212) | [ACM MM](https://doi.org/10.1145/3394171.3414017) | 2020-04 | [GitHub](https://github.com/idealwhite/TDANet)<br>![Stars](https://img.shields.io/github/stars/idealwhite/TDANet.svg?style=social&label=Star) |

[↑ Browse](#top)

<a id="embeddings"></a>

#### 2.1.2 Embedding and feature conditioning · 92

**2026**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Behavior-Aligned Embodied Visual Restoration for Vision-Language-Action Models in Smoke-Obscured Environments**](https://arxiv.org/abs/2612.10315) | arXiv | 2026-12 | [Project](https://github.com/QianfengY/SmokeVLA) |
| [**Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering**](https://arxiv.org/abs/2612.14084) | arXiv | 2026-12 | [Project](https://xupaya.github.io/dragent/) |
| [**Looped Conditioning for Generative Image Restoration**](https://arxiv.org/abs/2612.10918) | arXiv | 2026-12 | — |
| [**Privileged Semantic Information Bottleneck for Efficient Low-Light Image Enhancement**](https://arxiv.org/abs/2612.19553) | AAAI 2027 (accepted) | 2026-12 | — |
| [**FreeDeshadow: Shadow Removal for User-Specified Objects With Multimodal Prompts**](https://arxiv.org/abs/2611.14608) | arXiv | 2026-11 | [Project](https://wzlwlm13.github.io/FreeDeshadow) |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) | arXiv | 2026-11 | — |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) | arXiv | 2026-11 | — |
| [**Omni-H3-Image: Constrained Foundation Priors Usher in a New Era of All-in-One Blind Image Restoration**](https://arxiv.org/abs/2611.28836) | arXiv | 2026-11 | [GitHub](https://github.com/RedRoman/Omni-H3)<br>![Stars](https://img.shields.io/github/stars/RedRoman/Omni-H3.svg?style=social&label=Star) |
| [**TDD: Target-Discrepancy Distillation for Underwater Image Enhancement**](https://arxiv.org/abs/2611.32467) | arXiv | 2026-11 | — |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) | arXiv | 2026-10 | — |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) | [ECCVW](https://medfmb.github.io/) | 2026-10 | — |
| [**CrossPair: Unlocking Generalist Visual Transformation Learning in Image Editors**](https://arxiv.org/abs/2610.34333) | arXiv | 2026-10 | — |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) ‡ | WACV 2027 (accepted) | 2026-10 | — |
| [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) | [ACCV](https://accv2026.org/conference-program/) | 2026-09 | [GitHub](https://github.com/suleymanaslan/imir) |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) | arXiv | 2026-08 | — |
| [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) ‡ | arXiv | 2026-08 | [GitHub](https://github.com/Cad-Kernel/MIRAGE-CAD) |
| [**Simon-SR: Spatially Adaptive Modulation and Visual Prompt Adaptation for Text-Reinforced Super-Resolution**](https://arxiv.org/abs/2607.09351) | arXiv | 2026-07 | [GitHub](https://github.com/CHT05017/ICAIS26-SimonSR) |
| [**CMDiff: Cross Modality Guidance for Guided Thermal Super-Resolution with Diffusion Models**](https://arxiv.org/abs/2612.25995) | [IJCNN](https://doi.org/10.1109/ijcnn69854.2026.11728971) | 2026-06 | [GitHub](https://github.com/xjcong404/CMDiff) |
| [**CogSENet: Blind Image Deblurring with Blur-Conditioned Semantic Routing and Explicit Frequency Fusion**](https://eccv.ecva.net/virtual/2026/poster/3247) | ECCV | 2026-06 | — |
| [**Inverting the Streaming-Diffusion Bottleneck: Video-Rate MLLM-Conditioned Edit Diffusion on a Consumer GPU**](https://arxiv.org/abs/2606.05981) ‡ | arXiv | 2026-06 | [GitHub](https://github.com/otanl/dreamlite-stream)<br>![Stars](https://img.shields.io/github/stars/otanl/dreamlite-stream.svg?style=social&label=Star) |
| [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://arxiv.org/abs/2606.16401) | [BMVC](https://doi.org/10.5244/c.40.175) | 2026-06 | [GitHub](https://github.com/batuhanntosun/RG-FVR) |
| [**Enhancing Single-Image Facial Demorphing using Multimodal Large Language Models**](https://arxiv.org/abs/2605.25442) | arXiv | 2026-05 | [Weights](https://huggingface.co/nitishshukla/demorphing_model_weights) |
| [**JoyAI-Image: Awaking Spatial Intelligence in Unified Multimodal Understanding and Generation**](https://arxiv.org/abs/2605.04128) ‡ | arXiv | 2026-05 | [GitHub](https://github.com/jd-opensource/JoyAI-Image)<br>![Stars](https://img.shields.io/github/stars/jd-opensource/JoyAI-Image.svg?style=social&label=Star) |
| [**Leveraging Multimodal Large Language Models for All-in-One Image Restoration via a Mixture of Frequency Experts**](https://arxiv.org/abs/2605.11444) | arXiv | 2026-05 | — |
| [**OmniColor: A Unified Framework for Multi-modal Lineart Colorization**](https://eccv.ecva.net/virtual/2026/poster/4348) | ECCV | 2026-03 | [GitHub](https://github.com/zhangxulu1996/OmniColor)<br>![Stars](https://img.shields.io/github/stars/zhangxulu1996/OmniColor.svg?style=social&label=Star) |
| [**Semantic Prior Embedding for Language-Guided Medical Image Reconstruction Quality Enhancement**](https://openalex.org/works/W7203998002) | [BIC](https://doi.org/10.1145/3809986.3810128) | 2026-03 | — |
| [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://arxiv.org/abs/2602.23890) | [TIP](https://doi.org/10.1109/tip.2026.3671639) | 2026-02 | [GitHub](https://github.com/nathan66666/DACESR) |
| [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://arxiv.org/abs/2601.02763) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38284) | 2026-01 | [GitHub](https://github.com/House-yuyu/ClearAIR)<br>![Stars](https://img.shields.io/github/stars/House-yuyu/ClearAIR.svg?style=social&label=Star) |
| [**SCENE: Semantic-aware Codec Enhancement with Neural Embeddings**](https://arxiv.org/abs/2601.22189) | [ICASSP](https://doi.org/10.1109/ICASSP55912.2026.11460563) | 2026-01 | — |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |

**2025**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) ‡ | arXiv | 2025-12 | [GitHub](https://github.com/Liuxinyv/ReViSE) |
| [**Vision-Language Model Guided Image Restoration**](https://arxiv.org/abs/2512.17292) | [IVC](https://doi.org/10.1016/j.imavis.2026.106091) | 2025-12 | — |
| [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://arxiv.org/abs/2511.12525) | [AAAI](https://doi.org/10.1609/aaai.v40i8.37548) | 2025-11 | [GitHub](https://github.com/doudou845133/MdaIF)<br>![Stars](https://img.shields.io/github/stars/doudou845133/MdaIF.svg?style=social&label=Star) |
| [**A structural information-guided cross-modal method for damaged inscription inpainting via vision-language models**](https://doi.org/10.1038/s40494-025-02059-1) | npj Heritage Science | 2025-10 | [GitHub](https://github.com/liuyunjing0306/CINet)<br>![Stars](https://img.shields.io/github/stars/liuyunjing0306/CINet.svg?style=social&label=Star) |
| [**CMDiff: Clip-guided multi-dimension mamba diffusion model for low light image enhancement**](https://openalex.org/works/W4415300498) | [Image and Vision Computing](https://doi.org/10.1016/j.imavis.2025.105787) | 2025-10 | [GitHub](https://github.com/realChengboYU/CMDiff)<br>![Stars](https://img.shields.io/github/stars/realChengboYU/CMDiff.svg?style=social&label=Star) |
| [**Dataset Distillation for Super-Resolution without Class Labels and Pre-trained Models**](https://arxiv.org/abs/2509.14777) | [SPL](https://doi.org/10.1109/lsp.2025.3611694) | 2025-09 | [GitHub](https://github.com/sunwoocho/SRDD)<br>![Stars](https://img.shields.io/github/stars/sunwoocho/SRDD.svg?style=social&label=Star) |
| [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://arxiv.org/abs/2606.07024) ‡ | [IEEE Access](https://doi.org/10.1109/access.2025.3604810) | 2025-09 | [GitHub](https://github.com/mskimS2/GuideCAD) |
| [**LucidFlux: Caption-Free Universal Image Restoration via a Large-Scale Diffusion Transformer**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8ac80f6cdd1fffc43a4ba4ba49f40186-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/W2GenAI-Lab/LucidFlux) |
| [**Query-Kontext: An Unified Multimodal Model for Image Generation and Editing**](https://eccv.ecva.net/virtual/2026/poster/3482) ‡ | ECCV | 2025-09 | — |
| [**Zero-Shot Image Super-Resolution Using Prompt-Driven Vision-Language Foundation Models Without Task-Specific Fine-Tuning**](https://www.researchsquare.com/article/rs-7346896/latest.pdf) | [SIVP](https://doi.org/10.1007/s11760-026-05140-9) | 2025-09 | — |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) | IJCAI | 2025-08 | — |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) | Scientific Reports | 2025-08 | — |
| [**TPWGAN: Wavelet-aware text prior guided super-resolution for scene text images**](https://openalex.org/works/W4413770997) ‡ | [Image and Vision Computing](https://doi.org/10.1016/j.imavis.2025.105707) | 2025-08* | — |
| [**VLM-Augmented Degradation Modeling for Image Restoration Under Adverse Weather Conditions**](https://arxiv.org/abs/2511.16998) | [ICAC](https://doi.org/10.1109/icac65379.2025.11196306) | 2025-08 | — |
| [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/wangsen99/GEFU) |
| [**HVI-CIDNet+: Beyond Extreme Darkness for Low-Light Image Enhancement**](https://arxiv.org/abs/2507.06814) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3710237) | 2025-07 | [GitHub](https://github.com/Fediory/HVI-CIDNet)<br>![Stars](https://img.shields.io/github/stars/Fediory/HVI-CIDNet.svg?style=social&label=Star) |
| [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://arxiv.org/abs/2507.06140) | [TRPMS](https://doi.org/10.1109/trpms.2025.3638141) | 2025-07 | [GitHub](https://github.com/hao1635/LangMamba)<br>![Stars](https://img.shields.io/github/stars/hao1635/LangMamba.svg?style=social&label=Star) |
| [**ModalFormer: Multimodal Transformer for Low-Light Image Enhancement**](https://www.mdpi.com/2313-433X/12/11/566) | Journal of Imaging | 2025-07 | [GitHub](https://github.com/albrateanu/ModalFormer)<br>![Stars](https://img.shields.io/github/stars/albrateanu/ModalFormer.svg?style=social&label=Star) |
| [**M2Restore: Mixture-of-Experts-based Mamba-CNN Fusion Framework for All-in-One Image Restoration**](https://arxiv.org/abs/2506.07814) | [TIP](https://doi.org/10.1109/tip.2025.3638662) | 2025-06 | [GitHub](https://github.com/yz-wang/M2Restore)<br>![Stars](https://img.shields.io/github/stars/yz-wang/M2Restore.svg?style=social&label=Star) |
| [**A Preliminary Study on GPT-Image Generation Model for Image Restoration**](https://arxiv.org/abs/2505.05621) | [ICME](https://doi.org/10.1109/ICME66108.2026.11791466) | 2025-05 | [Project](https://github.com/noxsine/GPT_Restoration) |
| [**CLIP-aware Domain-Adaptive Super-Resolution**](https://arxiv.org/abs/2505.12391) · CDASR | [Multimedia Systems](https://link.springer.com/article/10.1007/s00530-025-01849-8) | 2025-05 | — |
| [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) † | NeurIPS | 2025-05 | [GitHub](https://github.com/PKU-YuanGroup/ImgEdit) |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) ‡ | arXiv | 2025-05 | — |
| [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://arxiv.org/abs/2505.23010) | [TGRS](https://doi.org/10.1109/tgrs.2025.3612420) | 2025-05 | [GitHub](https://github.com/Mr-Bamboo/SeG-SR) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) | CVPR | 2025-04 | — |
| [**Controlling vision-language model for enhancing image restoration**](https://openalex.org/works/W4409252419) | [IVC](https://doi.org/10.1016/j.imavis.2025.105538) | 2025-04* | — |
| [**Dual Prompting Image Restoration with Diffusion Transformers**](https://openaccess.thecvf.com/content/CVPR2025/html/Kong_Dual_Prompting_Image_Restoration_with_Diffusion_Transformers_CVPR_2025_paper.html) | CVPR | 2025-04 | [GitHub](https://github.com/kongdehong/DPIR) |
| [**TextSplat: Text-Guided Semantic Fusion for Generalizable Gaussian Splatting**](https://arxiv.org/abs/2504.09588) | [ACM MM](https://doi.org/10.1145/3746027.3755516) | 2025-04 | — |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://arxiv.org/abs/2504.08219) | [ICME](https://doi.org/10.1109/icme59968.2025.11209564) | 2025-04 | — |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) | arXiv | 2025-03 | — |
| [**CLIP-RestoreX: Restore Image Structure and Perception in Exposure Correction**](https://openalex.org/works/W4409368387) | [AAAI](https://doi.org/10.1609/aaai.v39i4.32392) | 2025-03 | [Project](https://github.com/HXDreamChaser/CLIP-RestoreX) |
| [**MegaSR: Mining Customized Semantics and Expressive Guidance for Real-World Image Super-Resolution**](https://arxiv.org/abs/2503.08096) | arXiv | 2025-03 | [Project](https://github.com/striveAgain/MegaSR) |
| [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://arxiv.org/abs/2503.09013) | [TIP](https://doi.org/10.1109/tip.2025.3627860) | 2025-03 | [GitHub](https://github.com/RongxinL/CyclicPrompt) |
| [**UniCoRN: Latent Diffusion-based Unified Controllable Image Restoration Network across Multiple Degradations**](https://openaccess.thecvf.com/content/WACV2026/html/Mandal_UniCoRN_Latent_Diffusion-based_Unified_Controllable_Image_Restoration_Network_across_Multiple_WACV_2026_paper.html) | WACV | 2025-03 | [Project](https://github.com/unc-vcail/unicorn) |
| [**Semantic-Aware Guidance for Blind Super-Resolution of Remote Sensing Images**](https://openalex.org/works/W4406856665) | [GRSL](https://doi.org/10.1109/lgrs.2025.3534824) | 2025-01 | — |

**2024 and earlier**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**CLIP-SR: Collaborative Linguistic and Image Processing for Super-Resolution**](https://arxiv.org/abs/2412.11609) | [TMM](https://doi.org/10.1109/tmm.2025.3618555) | 2024-12 | [GitHub](https://github.com/hengliusky/CLIP-SR) |
| [**Leveraging Language-Aligned Visual Knowledge for Remote Sensing Image Spectral Super-Resolution**](https://openalex.org/works/W4407737730) | [WHISPERS](https://doi.org/10.1109/whispers65427.2024.10876515) | 2024-12 | [Project](https://github.com/Mr-Bamboo/LAVER) |
| [**MGFusion: a multimodal large language model-guided information perception for infrared and visible image fusion**](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2024.1521603/full) | Front. Neurorobot. | 2024-12 | — |
| [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://www.researchsquare.com/article/rs-5715761/latest.pdf) | [TVC](https://doi.org/10.1007/s00371-026-04362-9) | 2024-12 | [GitHub](https://github.com/QianfengY/TVI-Derain) |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://arxiv.org/abs/2411.07445) | [TMM](https://doi.org/10.1109/tmm.2025.3535316) | 2024-11 | — |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://arxiv.org/abs/2408.14342) | [TRPMS](https://doi.org/10.1109/trpms.2025.3628646) | 2024-08 | — |
| [**CLII: Visual-Text Inpainting via Cross-Modal Predictive Interaction**](https://arxiv.org/abs/2407.16204) | arXiv | 2024-07 | — |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://arxiv.org/abs/2407.03636) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3629686) | 2024-07 | — |
| [**SSP-IR: Semantic and Structure Priors for Diffusion-based Realistic Image Restoration**](https://arxiv.org/abs/2407.03635) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3538772) | 2024-07 | [GitHub](https://github.com/zyhrainbow/SSP-IR) |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) | CVPR | 2024-06 | — |
| [**Lightweight Super-Resolution for Chinese Scene Images Incorporating Textual Semantic Priors**](https://openalex.org/works/W4402351588) ‡ | [IJCNN](https://doi.org/10.1109/ijcnn60899.2024.10650955) | 2024-06 | — |
| [**Photo-Realistic Image Restoration in the Wild with Controlled Vision-Language Models**](https://arxiv.org/abs/2404.09732) | [CVPRW](https://doi.org/10.1109/cvprw63382.2024.00658) | 2024-04 | [GitHub](https://github.com/Algolzw/daclip-uir) |
| [**Boosting Image Restoration via Priors from Pre-trained Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Xu_Boosting_Image_Restoration_via_Priors_from_Pre-trained_Models_CVPR_2024_paper.html) · PTG-RM | CVPR | 2024-03 | [GitHub](https://github.com/xiaogang00/pretrain_model_boost_restoration)<br>![Stars](https://img.shields.io/github/stars/xiaogang00/pretrain_model_boost_restoration.svg?style=social&label=Star) |
| [**Transfer CLIP for Generalizable Image Denoising**](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Transfer_CLIP_for_Generalizable_Image_Denoising_CVPR_2024_paper.html) · CLIPDenoising | CVPR | 2024-03 | [GitHub](https://github.com/alwaysuu/CLIPDenoising) |
| [**Scene text image super-resolution via textual reasoning and multiscale cross-convolution**](https://openalex.org/works/W4391256103) | [Applied Intelligence](https://doi.org/10.1007/s10489-023-05251-7) | 2024-01 | — |
| [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) ‡ | CVPR | 2024-01 | [GitHub](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| [**Improving Image Restoration through Removing Degradations in Textual Representations**](https://openaccess.thecvf.com/content/CVPR2024/html/Lin_Improving_Image_Restoration_through_Removing_Degradations_in_Textual_Representations_CVPR_2024_paper.html) | CVPR | 2023-12 | [GitHub](https://github.com/mrluin/TextualDegRemoval) |
| [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) · MPerceiver *secondary* | CVPR | 2023-12 | [GitHub](https://github.com/hhb072/MPerceiver-Code) |
| [**CoSeR: Bridging image and language for cognitive super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_CoSeR_Bridging_Image_and_Language_for_Cognitive_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-11 | [Project](https://github.com/VINHYU/CoSeR) |
| [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/cswry/SeeSR) |
| [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) · DA-CLIP *secondary* | ICLR | 2023-10 | [GitHub](https://github.com/Algolzw/daclip-uir) |
| [**Guiding Instruction-based Image Editing via Multimodal Large Language Models**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f0e91b1314fa5eabf1d7ef6d1561ecec-Abstract-Conference.html) · MGIE ‡ | ICLR | 2023-09 | [Project](https://mllm-ie.github.io) |
| [**Exploring the Application of Large-Scale Pre-Trained Models on Adverse Weather Removal**](https://arxiv.org/abs/2306.09008) | [TIP](https://doi.org/10.1109/TIP.2024.3368961) | 2023-06 | — |
| [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://arxiv.org/abs/2302.14736) | [TVCG](https://doi.org/10.1109/TVCG.2025.3550844) | 2023-02 | [GitHub](https://github.com/yunpeng1998/TextIR) |
| [**Improving Cross-modal Alignment for Text-Guided Image Inpainting**](https://aclanthology.org/2023.eacl-main.250/) | EACL | 2023-01 | — |
| [**C3-STISR: Scene Text Image Super-resolution with Triple Clues**](https://www.ijcai.org/proceedings/2022/238) | IJCAI | 2022-04 | [GitHub](https://github.com/zhaominyiz/C3-STISR)<br>![Stars](https://img.shields.io/github/stars/zhaominyiz/C3-STISR.svg?style=social&label=Star) |

[↑ Browse](#top)

<a id="regions"></a>

#### 2.1.3 Region and subject awareness · 107

**2026**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) | arXiv | 2026-12 | — |
| [**EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement**](https://arxiv.org/abs/2612.16763) | arXiv | 2026-12 | — |
| [**GoLoIR: A Global-to-Local Image Restoration Agent with Closed-Loop Mixture-of-Skills Evolution**](https://arxiv.org/abs/2612.16716) | arXiv | 2026-12 | [Project](https://github.com/guanqiyuan/GoLoIR) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| [**R³: Region-Relation Reasoning for All-in-One Image Restoration**](https://arxiv.org/abs/2612.08933) | arXiv | 2026-12 | — |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) | arXiv | 2026-11 | — |
| [**FreeDeshadow: Shadow Removal for User-Specified Objects With Multimodal Prompts**](https://arxiv.org/abs/2611.14608) | arXiv | 2026-11 | [Project](https://wzlwlm13.github.io/FreeDeshadow) |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) | arXiv | 2026-11 | — |
| [**Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning**](https://neurips.cc/virtual/2026/poster/150742) | NeurIPS | 2026-11 | [GitHub](https://github.com/jasonleex1995/TAISR_needs_Reasoning) |
| [**Single Image Super-Resolution via Semantic Prompt and Cross-Modal Training on Content Area**](https://arxiv.org/abs/2611.12025) | arXiv | 2026-11 | — |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) | arXiv | 2026-10 | — |
| [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) | arXiv | 2026-10 | [GitHub](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://arxiv.org/abs/2609.01148) | [ECCV](https://doi.org/10.1007/978-3-032-37490-5_32) | 2026-09 | [GitHub](https://github.com/DragonisCV/EyeControl) |
| [**Paint Anything: Toward Any-Color Controllable Image Generation and Editing**](https://neurips.cc/virtual/2026/poster/149500) ‡ | NeurIPS | 2026-09 | — |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://arxiv.org/abs/2609.24768) | [ACM MM](https://doi.org/10.1145/3767308.3835726) | 2026-09 | — |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://arxiv.org/abs/2608.14543) | [ECCV WS (LoViF)](https://openreview.net/forum?id=U8oZPCQSm3) | 2026-08 | — |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) | arXiv | 2026-08 | — |
| [**ConFusion: Continuous Fusion Space Learning for Fine-Grained Controllable Infrared and Visible Image Fusion**](https://arxiv.org/abs/2607.23600) | [ACM MM](https://doi.org/10.1145/3767308.3836300) | 2026-07 | [GitHub](https://github.com/HeyufeiAnto/Confusion)<br>![Stars](https://img.shields.io/github/stars/HeyufeiAnto/Confusion.svg?style=social&label=Star) |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://openalex.org/works/W7164191635) | [AIR](https://link.springer.com/article/10.1007/s10462-026-11602-w) | 2026-06 | — |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) | arXiv | 2026-06 | — |
| [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://arxiv.org/abs/2606.16401) | [BMVC](https://doi.org/10.5244/c.40.175) | 2026-06 | [GitHub](https://github.com/batuhanntosun/RG-FVR) |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) ‡ | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner) |
| [**Enhancing Single-Image Facial Demorphing using Multimodal Large Language Models**](https://arxiv.org/abs/2605.25442) | arXiv | 2026-05 | [Weights](https://huggingface.co/nitishshukla/demorphing_model_weights) |
| [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) ‡ *restorer* | arXiv | 2026-05 | [GitHub](https://github.com/GeorgeMLP/sketch_edit) |
| [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/NothingIknow/VLM-CC) |
| [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) ‡ | arXiv | 2026-04 | [GitHub](https://github.com/KlingAIResearch/ATR) |
| [**Disentangled Textual Priors for Diffusion-based Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Disentangled_Textual_Priors_for_Diffusion-based_Image_Super-Resolution_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/JL6666JL/DTPSR) |
| [**Empowering Semantic-Sensitive Underwater Image Enhancement with VLM**](https://arxiv.org/abs/2603.12773) | [AAAI](https://doi.org/10.1609/aaai.v40i5.37376) | 2026-03 | — |
| [**OmniColor: A Unified Framework for Multi-modal Lineart Colorization**](https://eccv.ecva.net/virtual/2026/poster/4348) | ECCV | 2026-03 | [GitHub](https://github.com/zhangxulu1996/OmniColor) |
| [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) ‡ | ICML | 2026-02 | [GitHub](https://github.com/langmanbusi/CoCoEdit) |
| [**Interaction-Consistent Object Removal via MLLM-Based Reasoning**](https://arxiv.org/abs/2602.01298) ‡ | arXiv | 2026-02 | [GitHub](https://github.com/TainanKyle/REORM)<br>![Stars](https://img.shields.io/github/stars/TainanKyle/REORM.svg?style=social&label=Star) |
| [**MCIE: Multimodal LLM-Driven Complex Instruction Image Editing with Spatial Guidance**](https://arxiv.org/abs/2602.07993) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i4.37225) | 2026-02 | — |
| [**Tiled Prompts: Overcoming Prompt Misguidance in Image and Video Super-Resolution**](https://eccv.ecva.net/virtual/2026/poster/4355) | ECCV | 2026-02 | [Project](https://bryanswkim.github.io/tiled-prompts/) |
| [**TEXTS-Diff: Texts-Aware Diffusion Model for Real-World Text Image Super-Resolution**](https://arxiv.org/abs/2601.17340) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11460382) | 2026-01 | — |

**2025**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**EditMGT: Unleashing Potentials of Masked Generative Transformers in Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Chow_EditMGT_Unleashing_Potentials_of_Masked_Generative_Transformers_in_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2025-12 | [GitHub](https://github.com/weichow23/EditMGT) |
| [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) ‡ | ECCV | 2025-12 | [GitHub](https://github.com/JIA-Lab-research/RePlan) |
| [**Towards Unified Semantic and Controllable Image Fusion: A Diffusion Transformer Approach**](https://arxiv.org/abs/2512.07170) | [TPAMI](https://doi.org/10.1109/tpami.2025.3642842) | 2025-12 | [GitHub](https://github.com/Henry-Lee-real/DiTFuse) |
| [**Unified Diffusion Transformer for High-fidelity Text-Aware Image Restoration**](https://arxiv.org/abs/2512.08922) | arXiv | 2025-12 | [GitHub](https://github.com/cvlab-kaist/UniT) |
| [**Measurement-Constrained Sampling for Text-Prompted Blind Face Restoration**](https://arxiv.org/abs/2511.14213) | arXiv | 2025-11 | — |
| [**PerTouch: VLM-Driven Agent for Personalized and Semantic Image Retouching**](https://arxiv.org/abs/2511.12998) | [AAAI](https://doi.org/10.1609/aaai.v40i4.37264) | 2025-11 | [GitHub](https://github.com/Auroral703/PerTouch)<br>![Stars](https://img.shields.io/github/stars/Auroral703/PerTouch.svg?style=social&label=Star) |
| [**Prompt-Based Consistent Video Colorization**](https://arxiv.org/abs/2511.22330) | [ICIAP](https://doi.org/10.1007/978-3-032-10185-3_43) | 2025-11 | — |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://arxiv.org/abs/2511.13478) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i6.42464) | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) ‡ | arXiv | 2025-11 | — |
| [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://arxiv.org/abs/2510.13084) ‡ | [PR](https://doi.org/10.1016/j.patcog.2026.115113) | 2025-10 | [GitHub](https://github.com/yiiizuo/Edit-Your-Interest) |
| [**GLYPH-SR: Can We Achieve Both High-Quality Image Super-Resolution and High-Fidelity Text Recovery via VLM-Guided Latent Diffusion Model?**](https://arxiv.org/abs/2510.26339) | arXiv | 2025-10 | — |
| [**Region in Context: Text-condition Image editing with Human-like semantic reasoning**](https://arxiv.org/abs/2510.16772) ‡ | arXiv | 2025-10 | [GitHub](https://github.com/thuyvuphuong/Region-in-Context)<br>![Stars](https://img.shields.io/github/stars/thuyvuphuong/Region-in-Context.svg?style=social&label=Star) |
| [**SRSR: Enhancing Semantic Accuracy in Real-World Image Super-Resolution with Spatially Re-Focused Text-Conditioning**](https://neurips.cc/virtual/2025/poster/115714) | NeurIPS | 2025-10 | — |
| [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) | ICCV | 2025-10 | [GitHub](https://github.com/Roveer/Patch-Based-Adapter) |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) ‡ | CVPRW | 2025-09 | [Project](https://instructvton.github.io/instruct-vton.github.io/) |
| [**LaTo: Landmark-Tokenized Diffusion Transformer for Fine-Grained Human Face Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/074b0ec9ba8709ce2d14cd46ea7294e9-Abstract-Conference.html) ‡ | ICLR | 2025-09 | [GitHub](https://github.com/alibaba/landmark-tokenized-dit) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) ‡ | arXiv | 2025-09 | — |
| [**RIS-FUSION: Rethinking Text-Driven Infrared and Visible Image Fusion from the Perspective of Referring Image Segmentation**](https://arxiv.org/abs/2509.12710) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11460485) | 2025-09 | [GitHub](https://github.com/SijuMa2003/RIS-FUSION) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) ‡ | Journal of Multimedia Information System | 2025-09 | — |
| [**When MLLMs Meet Compression Distortion: A Coding Paradigm Tailored to MLLMs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0cf3e7eefb9d643e93e16ff1d94090a7-Abstract-Conference.html) ‡ | ICLR | 2025-09 | [GitHub](https://github.com/jmliu206/CoTAM)<br>![Stars](https://img.shields.io/github/stars/jmliu206/CoTAM.svg?style=social&label=Star) |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) | arXiv | 2025-08 | — |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) | arXiv | 2025-08 | — |
| [**LLaVA-based semantic feature modulation diffusion model for underwater image enhancement**](https://openalex.org/works/W4412724368) | [Information Fusion](https://doi.org/10.1016/j.inffus.2025.103566) | 2025-07* | — |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) ‡ *restorer* | NeurIPS | 2025-06 | — |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://openalex.org/works/W4411631837) | [ICMR](https://doi.org/10.1145/3731715.3733439) | 2025-06 | — |
| [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) | ICLR | 2025-06 | [GitHub](https://github.com/cvlab-kaist/TAIR) |
| [**Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html) · TADiSR | NeurIPS | 2025-06 | [GitHub](https://github.com/mingcv/TADiSR) |
| [**Textual Semantic Guidance for Infrared and Visible Image Fusion**](https://www.ejournal.org.cn/en/article/doi/10.12263/DZXB.20250906/) | Acta Electronica Sinica | 2025-06 | — |
| [**EAM: Enhancing Anything with Diffusion Transformers for Blind Super-Resolution**](https://arxiv.org/abs/2505.05209) | arXiv | 2025-05 | — |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) ‡ | arXiv | 2025-05 | — |
| [**OmniFuse: Composite Degradation-Robust Image Fusion with Language-Driven Semantics**](https://openalex.org/works/W4410226793) | [TPAMI](https://doi.org/10.1109/tpami.2025.3568433) | 2025-05 | [GitHub](https://github.com/HaoZhang1018/OmniFuse)<br>![Stars](https://img.shields.io/github/stars/HaoZhang1018/OmniFuse.svg?style=social&label=Star) |
| [**TextSR: Diffusion Super-Resolution with Multilingual OCR Guidance**](https://arxiv.org/abs/2505.23119) | arXiv | 2025-05 | — |
| [**DSPO: Direct Semantic Preference Optimization for Real-World Image Super-Resolution**](https://arxiv.org/abs/2504.15176) | [ACM MM](https://doi.org/10.1145/3767308.3835421) | 2025-04 | — |
| [**InstructRestore: Region-Customized Image Restoration with Human Instructions**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3fb97beb678a1c46bf25f40b3a8c6f98-Abstract-Conference.html) | NeurIPS | 2025-03 | [GitHub](https://github.com/shuaizhengliu/InstructRestore)<br>![Stars](https://img.shields.io/github/stars/shuaizhengliu/InstructRestore.svg?style=social&label=Star) |
| [**Prompt-Guided Region-Adaptive Enhancement for Aesthetic Low-Light Imaging**](https://arxiv.org/abs/2503.08276) · PromptLNet | [PRCV](https://doi.org/10.1007/978-981-95-5702-8_37) | 2025-03 | — |
| [**The Power of Context: How Multimodality Improves Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Mei_The_Power_of_Context_How_Multimodality_Improves_Image_Super-Resolution_CVPR_2025_paper.html) | CVPR | 2025-03 | [Project](https://mmsr.kfmei.com/) |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) | arXiv | 2025-02 | — |
| [**Natural Language Supervision for Low-light Image Enhancement**](https://arxiv.org/abs/2501.06546) | arXiv | 2025-01 | — |
| [**TSCnet: A Text-driven Semantic-level Controllable Framework for Customized Low-Light Image Enhancement**](https://arxiv.org/abs/2503.08168) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2025.129509) | 2025-01* | [Project](https://miaorain.github.io/lowlight09.github.io/) |

**2024 and earlier**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**BrushEdit: All-In-One Image Inpainting and Editing**](https://arxiv.org/abs/2412.10316) ‡ | [TPAMI](https://doi.org/10.1109/tpami.2026.3695011) | 2024-12 | [GitHub](https://github.com/TencentARC/BrushEdit) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) | arXiv | 2024-12 | — |
| [**HoliSDiP: Image Super-Resolution via Holistic Semantics and Diffusion Prior**](https://arxiv.org/abs/2411.18662) | arXiv | 2024-11 | [GitHub](https://github.com/liyuantsao/HoliSDiP) |
| [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://arxiv.org/abs/2411.19050) | [WACV](https://doi.org/10.1109/wacv61041.2025.00592) | 2024-11 | [GitHub](https://github.com/cilabuniba/i-dream-my-painting) |
| [**LLV-FSR: Exploiting Large Language-Vision Prior for Face Super-resolution**](https://arxiv.org/abs/2411.09293) | arXiv | 2024-11 | [Project](https://github.com/wcy-cs/LLV-FSR) |
| [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/robbyant-research/MagicQuill) |
| [**LLMCO4MR: LLMs-Aided Neural Combinatorial Optimization for Ancient Manuscript Restoration from Fragments with Case Studies on Dunhuang**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9585_ECCV_2024_paper.php) | ECCV | 2024-10 | — |
| [**Overcoming False Illusions in Real-World Face Restoration with Multi-Modal Guided Diffusion Model**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ded9f389a6f9fd1ef6151bac4e7a04a-Abstract-Conference.html) | ICLR | 2024-10 | [Project](https://github.com/KD-TAO/MGFR) |
| [**Text-DiFuse: An interactive multi-modal image fusion framework based on text-modulated diffusion model**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45e409b46bebd648e9041a628a1a9964-Abstract-Conference.html) | NeurIPS | 2024-10 | [GitHub](https://github.com/Leiii-Cao/Text-DiFuse)<br>![Stars](https://img.shields.io/github/stars/Leiii-Cao/Text-DiFuse.svg?style=social&label=Star) |
| [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) ‡ | NeurIPS | 2024-10 | [GitHub](https://github.com/SkyworkAI/Vitron) |
| [**Improving Text-guided Object Inpainting with Semantic Pre-inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6251_ECCV_2024_paper.php) ‡ | ECCV | 2024-09 | [GitHub](https://github.com/Nnn-s/CATdiffusion) |
| [**HazeCLIP: Towards Language Guided Real-World Image Dehazing**](https://arxiv.org/abs/2407.13719) | [ICASSP](https://doi.org/10.1109/icassp49660.2025.10889509) | 2024-07 | [GitHub](https://github.com/Troivyn/HazeCLIP)<br>![Stars](https://img.shields.io/github/stars/Troivyn/HazeCLIP.svg?style=social&label=Star) |
| [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) ‡ | arXiv · CVPRW report | 2024-07 | [GitHub](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| [**Bimodal text-guided image restoration algorithm**](https://openalex.org/works/W4404479483) ‡ | [ICCIR](https://doi.org/10.1145/3687488.3687551) | 2024-06 | — |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) | CVPR | 2024-06 | — |
| [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://arxiv.org/abs/2404.18598) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i7.32797) | 2024-04 | [GitHub](https://github.com/Sealical/anywhere-multi-agent) |
| [**DiffBody: Human Body Image Restoration with Generative Diffusion Prior**](https://arxiv.org/abs/2404.03642) | [ICCP](https://doi.org/10.1109/iccp64821.2025.11143829) | 2024-04 | [GitHub](https://github.com/yimingz1218/DiffBody) |
| [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) ‡ | CVPR | 2024-04 | [Data](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://arxiv.org/abs/2403.12035) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i10.33203) | 2024-03 | [GitHub](https://github.com/zibojia/COCOCO) |
| [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) ‡ | CVPR | 2024-01 | [GitHub](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) | ECCV | 2023-12 | [GitHub](https://github.com/open-mmlab/PowerPaint) |
| [**Diffusing Colors: Image Colorization with Text Guided Diffusion**](https://arxiv.org/abs/2312.04145) | [SIGGRAPH Asia](https://doi.org/10.1145/3610548.3618180) | 2023-12 | — |
| [**DreamInpainter: Text-Guided Subject-Driven Image Inpainting with Diffusion Models**](https://arxiv.org/abs/2312.03771) ‡ | arXiv | 2023-12 | — |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) | arXiv | 2023-11 | — |
| [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](https://arxiv.org/abs/2311.00571) ‡ | arXiv | 2023-11 | [GitHub](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo)<br>![Stars](https://img.shields.io/github/stars/LLaVA-VL/LLaVA-Interactive-Demo.svg?style=social&label=Star) |
| [**Magicremover: Tuning-free Text-guided Image inpainting with Diffusion Models**](https://arxiv.org/abs/2310.02848) ‡ | arXiv | 2023-10 | [Project](https://github.com/exisas/Magicremover) |
| [**L-CoIns: Language-Based Colorization With Instance Awareness**](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_L-CoIns_Language-Based_Colorization_With_Instance_Awareness_CVPR_2023_paper.html) | CVPR | 2023-06 | [GitHub](https://github.com/changzheng123/L-CoIns) |
| [**InNeRF360: Text-Guided 3D-Consistent Object Inpainting on 360-degree Neural Radiance Fields**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InNeRF360_Text-Guided_3D-Consistent_Object_Inpainting_on_360-degree_Neural_Radiance_Fields_CVPR_2024_paper.html) ‡ | CVPR | 2023-05 | [GitHub](https://github.com/IVRL/InNeRF360)<br>![Stars](https://img.shields.io/github/stars/IVRL/InNeRF360.svg?style=social&label=Star) |
| [**Inst-Inpaint: Instructing to Remove Objects with Diffusion Models**](https://arxiv.org/abs/2304.03246) ‡ | [IJCV](https://doi.org/10.1007/s11263-026-03110-9) | 2023-04 | [GitHub](https://github.com/abyildirim/inst-inpaint)<br>![Stars](https://img.shields.io/github/stars/abyildirim/inst-inpaint.svg?style=social&label=Star) |
| [**MMC: Multi-modal colorization of images using textual description**](https://arxiv.org/abs/2304.11993) | [SIVP](https://doi.org/10.1007/s11760-024-03650-y) | 2023-04 | — |
| [**SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_SmartBrush_Text_and_Shape_Guided_Object_Inpainting_With_Diffusion_Model_CVPR_2023_paper.html) ‡ | CVPR | 2022-12 | — |
| [**Text-Guided Mask-Free Local Image Retouching**](https://arxiv.org/abs/2212.07603) | [ICME](https://doi.org/10.1109/icme55011.2023.00473) | 2022-12 | [GitHub](https://github.com/ZerunLiu/Text-Guided-Mask-Free-Local-Image-Retouching) |
| [**UniColor: A Unified Framework for Multi-Modal Colorization with Transformer**](https://arxiv.org/abs/2209.11223) | [TOG](https://doi.org/10.1145/3550454.3555471) | 2022-09 | [GitHub](https://github.com/luckyhzt/unicolor) |

[↑ Browse](#top)

<a id="degradation"></a>

### 2.2 Degradation Interpreter

What went wrong with the input? The signal identifies a degradation, its severity or the requested correction.

[Classification and embedding](#classification) · [Generated descriptions and scores](#descriptions) · [Task and degradation prompts](#task-prompts)

<a id="classification"></a>

#### 2.2.1 Classification and embedding · 63

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) | arXiv | 2026-11 | — |
| [**Beyond Additive Composition: Interventional Modeling of State-Dependent Cross-Degradation Responses for Composite Image Restoration**](https://arxiv.org/abs/2611.23889) | arXiv | 2026-11 | — |
| [**Decoupling Direction and Magnitude: Language-Steered Flow Matching for Super-Resolution in the Dark**](https://neurips.cc/virtual/2026/poster/149168) | NeurIPS | 2026-11 | [GitHub](https://github.com/moriyaya/DeLang-SR)<br>![Stars](https://img.shields.io/github/stars/moriyaya/DeLang-SR.svg?style=social&label=Star) |
| [**Omni-H3-Image: Constrained Foundation Priors Usher in a New Era of All-in-One Blind Image Restoration**](https://arxiv.org/abs/2611.28836) | arXiv | 2026-11 | [GitHub](https://github.com/RedRoman/Omni-H3) |
| [**TDD: Target-Discrepancy Distillation for Underwater Image Enhancement**](https://arxiv.org/abs/2611.32467) | arXiv | 2026-11 | — |
| [**Beyond Uniform Restoration: Empowering All-in-One Restoration with Pixel-Level Multimodal Guidance**](https://arxiv.org/abs/2608.09482) | [ACM MM](https://doi.org/10.1145/3767308.3835303) | 2026-08 | — |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) | arXiv | 2026-08 | — |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) | arXiv | 2026-08 | — |
| [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://arxiv.org/abs/2607.27898) | [ISPRS JPRS](https://doi.org/10.1016/j.isprsjprs.2026.07.028) | 2026-07 | [GitHub](https://github.com/zzaiyan/CoRE-UIR) |
| [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://arxiv.org/abs/2608.06939) | [TIP](https://doi.org/10.1109/tip.2026.3715751) | 2026-07 | [GitHub](https://github.com/fanamber831/DCMPC-Net) |
| [**All-in-one Adverse Weather Removal via Prior-modulated and Velocity-constrained Rectified Flow**](https://neurips.cc/virtual/2026/poster/149069) | NeurIPS | 2026-05 | [Project](https://github.com/dongw22/PVRF) |
| [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/NothingIknow/VLM-CC) |
| [**CDSM-Net: Mixed Degradation-Aware Image Restoration via Vision–Language Guidance and Multi-Label Semantic Modulation**](https://ieeexplore.ieee.org/ielx8/6287639/11323511/11455055.pdf?arnumber=11455055) | [IEEE Access](https://doi.org/10.1109/access.2026.3677023) | 2026-03 | — |
| [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://arxiv.org/abs/2601.02763) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38284) | 2026-01 | [GitHub](https://github.com/House-yuyu/ClearAIR) |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://arxiv.org/abs/2601.19129) | [ICASSP](https://doi.org/10.1109/ICASSP55912.2026.11462118) | 2026-01 | — |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| [**Learning Ordinal Degradation Representations with Textual Priors for Diffusion-Based Blind Image Super-Resolution**](https://arxiv.org/abs/2512.10340) | arXiv | 2025-12 | [Project](https://shyandram.dev/projects/diffusion-sr.html) |
| [**Vision-Language Model Guided Image Restoration**](https://arxiv.org/abs/2512.17292) | [IVC](https://doi.org/10.1016/j.imavis.2026.106091) | 2025-12 | — |
| [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://arxiv.org/abs/2511.12525) | [AAAI](https://doi.org/10.1609/aaai.v40i8.37548) | 2025-11 | [GitHub](https://github.com/doudou845133/MdaIF) |
| [**Mixture of Ranks with Degradation-Aware Routing for One-Step Real-World Image Super-Resolution**](https://arxiv.org/abs/2511.16024) | [AAAI](https://doi.org/10.1609/aaai.v40i6.42469) | 2025-11 | — |
| [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) | Scientific Reports | 2025-11 | [Data](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| [**Nested Unfolding Network for Real-World Concealed Object Segmentation**](https://arxiv.org/abs/2511.18164) | [ECCV](https://doi.org/10.1007/978-3-032-37372-4_12) | 2025-11 | [GitHub](https://github.com/ChunmingHe/NUN)<br>![Stars](https://img.shields.io/github/stars/ChunmingHe/NUN.svg?style=social&label=Star) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://arxiv.org/abs/2510.08508) | [JSTSP](https://doi.org/10.1109/jstsp.2025.3627128) | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**Enhancing Image Deraining Through VLM-Based Data Refinement and Classification**](https://openalex.org/works/W4413278383) | [ICIP](https://doi.org/10.1109/icip55913.2025.11084283) | 2025-08* | — |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) | Scientific Reports | 2025-08 | — |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://openalex.org/works/W4412563195) | [J. Imaging Inform. Med.](https://doi.org/10.1007/s10278-025-01617-0) | 2025-07 | — |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://d-nb.info/1375409638/34) | [VisIntell](https://doi.org/10.1007/s44267-025-00083-0) | 2025-07 | [Project](https://github.com/wangzrk/DehazeMamba) |
| [**HVI-CIDNet+: Beyond Extreme Darkness for Low-Light Image Enhancement**](https://arxiv.org/abs/2507.06814) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3710237) | 2025-07 | [GitHub](https://github.com/Fediory/HVI-CIDNet) |
| [**When Schrödinger Bridge Meets Real-World Image Dehazing with Unpaired Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Lan_When_Schrodinger_Bridge_Meets_Real-World_Image_Dehazing_with_Unpaired_Training_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/ywxjm/DehazeSB) |
| [**CLIP-driven rain perception: Adaptive deraining with pattern-aware network routing and mask-guided cross-attention**](https://arxiv.org/abs/2506.01366) | [PR](https://doi.org/10.1016/j.patcog.2025.112886) | 2025-06 | — |
| [**Degradation-Aware Image Enhancement via Vision-Language Classification**](https://arxiv.org/abs/2506.05450) | [MIPR](https://doi.org/10.1109/mipr67560.2025.00050) | 2025-06 | — |
| [**M2Restore: Mixture-of-Experts-based Mamba-CNN Fusion Framework for All-in-One Image Restoration**](https://arxiv.org/abs/2506.07814) | [TIP](https://doi.org/10.1109/tip.2025.3638662) | 2025-06 | [GitHub](https://github.com/yz-wang/M2Restore) |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) *restorer* | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1) |
| [**AgentPolyp: Accurate Polyp Segmentation via Image Enhancement Agent**](https://arxiv.org/abs/2504.10978) | [SPL](https://doi.org/10.1109/lsp.2025.3591721) | 2025-04 | — |
| [**DA2Diff: Exploring Degradation-aware Adaptive Diffusion Priors for All-in-One Weather Restoration**](https://arxiv.org/abs/2504.05135) | arXiv | 2025-04 | — |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://arxiv.org/abs/2504.08219) | [ICME](https://doi.org/10.1109/icme59968.2025.11209564) | 2025-04 | — |
| [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) | NeurIPS | 2025-03 | [GitHub](https://github.com/Linfeng-Tang/ControlFusion)<br>![Stars](https://img.shields.io/github/stars/Linfeng-Tang/ControlFusion.svg?style=social&label=Star) |
| [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) | ICCV | 2025-03 | [GitHub](https://github.com/ZhehuiWu/MP-HSIR) |
| [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) · PURE *restorer* | ICCV | 2025-03 | [GitHub](https://github.com/nonwhy/PURE) |
| [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://arxiv.org/abs/2503.09013) | [TIP](https://doi.org/10.1109/tip.2025.3627860) | 2025-03 | [GitHub](https://github.com/RongxinL/CyclicPrompt) |
| [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) · VLU-Net | CVPR | 2025-03 | [GitHub](https://github.com/xianggkl/VLU-Net) |
| [**RamIR: Reasoning and action prompting with Mamba for all-in-one image restoration**](https://openalex.org/works/W4406039833) | [Applied Intelligence](https://doi.org/10.1007/s10489-024-06226-y) | 2025-01 | — |
| [**Adaptive Fuzzy Degradation Perception Based on CLIP Prior for All-in-One Image Restoration**](https://openalex.org/works/W4405269928) | [TFS](https://doi.org/10.1109/tfuzz.2024.3512864) | 2024-12 | [Project](https://github.com/jackliu63656/ADPforAIR) |
| [**UniRestorer: Universal Image Restoration via Adaptively Estimating Image Degradation at Proper Granularity**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html) | ICLR | 2024-12 | [GitHub](https://github.com/mrluin/UniRestorer) |
| [**All-in-One Transformer for Image Restoration Under Adverse Weather Degradations**](https://arxiv.org/abs/2411.10708) · AllRestorer | [TPAMI](https://doi.org/10.1109/tpami.2026.3658598) | 2024-11 | — |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://arxiv.org/abs/2411.07445) | [TMM](https://doi.org/10.1109/tmm.2025.3535316) | 2024-11 | — |
| [**Leveraging vision-language prompts for real-world image restoration and enhancement**](https://openalex.org/works/W4404436689) | [CVIU](https://doi.org/10.1016/j.cviu.2024.104222) | 2024-11* | — |
| [**Multi-modal degradation feature learning for unified image restoration based on contrastive learning**](https://openalex.org/works/W4404635286) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2024.128955) | 2024-11* | — |
| [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) | arXiv | 2024-10 | [GitHub](https://github.com/shallowdream204/LoRA-IR) |
| [**DAP-LED: Learning Degradation-Aware Priors with CLIP for Joint Low-light Enhancement and Deblurring**](https://arxiv.org/abs/2409.13496) | [ICRA](https://doi.org/10.1109/icra55743.2025.11128232) | 2024-09 | [GitHub](https://github.com/DavisWANG0/DAP-LED)<br>![Stars](https://img.shields.io/github/stars/DavisWANG0/DAP-LED.svg?style=social&label=Star) |
| [**UIR-LoRA: Achieving Universal Image Restoration through Multiple Low-Rank Adaptation**](https://arxiv.org/abs/2409.20197) | arXiv | 2024-09 | [Project](https://github.com/Justones/UIR-LoRA) |
| [**AWRaCLe: All-Weather Image Restoration using Visual In-Context Learning**](https://arxiv.org/abs/2409.00263) | [AAAI](https://doi.org/10.1609/aaai.v39i6.32716) | 2024-08 | [GitHub](https://github.com/sudraj2002/AWRaCLe)<br>![Stars](https://img.shields.io/github/stars/sudraj2002/AWRaCLe.svg?style=social&label=Star) |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://arxiv.org/abs/2408.14342) | [TRPMS](https://doi.org/10.1109/trpms.2025.3628646) | 2024-08 | — |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://arxiv.org/abs/2407.03636) *secondary* | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3629686) | 2024-07 | — |
| [**OneRestore: A universal restoration framework for composite degradation**](https://arxiv.org/abs/2407.04621) | [ECCV](https://doi.org/10.1007/978-3-031-72655-2_15) | 2024-07 | [GitHub](https://github.com/gy65896/OneRestore)<br>![Stars](https://img.shields.io/github/stars/gy65896/OneRestore.svg?style=social&label=Star) |
| [**DaLPSR: Leverage Degradation-Aligned Language Prompt for Real-World Image Super-Resolution**](https://arxiv.org/abs/2406.16477) | [IVC](https://doi.org/10.1016/j.imavis.2026.105978) | 2024-06 | [GitHub](https://github.com/puppy210/DaLPSR) |
| [**Universal Image Restoration with Text Prompt Diffusion**](https://mdpi-res.com/d_attachment/sensors/sensors-24-03917/article_deploy/sensors-24-03917.pdf) | Sensors | 2024-06 | — |
| [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) · MPerceiver | CVPR | 2023-12 | [GitHub](https://github.com/hhb072/MPerceiver-Code) |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) | arXiv | 2023-11 | — |
| [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) | ECCV | 2023-10 | [GitHub](https://github.com/jiangyitong/AutoDIR) |
| [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) · DA-CLIP | ICLR | 2023-10 | [GitHub](https://github.com/Algolzw/daclip-uir) |
| [**LDP: Language-driven Dual-Pixel Image Defocus Deblurring Network**](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_LDP_Language-driven_Dual-Pixel_Image_Defocus_Deblurring_Network_CVPR_2024_paper.html) | CVPR | 2023-07 | [GitHub](https://github.com/noxsine/LDP)<br>![Stars](https://img.shields.io/github/stars/noxsine/LDP.svg?style=social&label=Star) |
| [**Exploring the Application of Large-Scale Pre-Trained Models on Adverse Weather Removal**](https://arxiv.org/abs/2306.09008) | [TIP](https://doi.org/10.1109/TIP.2024.3368961) | 2023-06 | — |

[↑ Browse](#top)

<a id="descriptions"></a>

#### 2.2.2 Generated descriptions and scores · 58

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**GoLoIR: A Global-to-Local Image Restoration Agent with Closed-Loop Mixture-of-Skills Evolution**](https://arxiv.org/abs/2612.16716) | arXiv | 2026-12 | [Project](https://github.com/guanqiyuan/GoLoIR) |
| [**R³: Region-Relation Reasoning for All-in-One Image Restoration**](https://arxiv.org/abs/2612.08933) | arXiv | 2026-12 | — |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) | arXiv | 2026-11 | — |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) | arXiv | 2026-11 | — |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) | arXiv | 2026-11 | — |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) | arXiv | 2026-11 | — |
| [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) | NeurIPS | 2026-11 | [GitHub](https://github.com/ChenDoubleJ/V2VFusion)<br>![Stars](https://img.shields.io/github/stars/ChenDoubleJ/V2VFusion.svg?style=social&label=Star) |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) | arXiv | 2026-10 | — |
| [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) | arXiv | 2026-10 | [GitHub](https://github.com/heli-qi/EORestore-Agent) |
| [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) | arXiv | 2026-10 | [GitHub](https://github.com/PolyU-VCLab/HarnessIR)<br>![Stars](https://img.shields.io/github/stars/PolyU-VCLab/HarnessIR.svg?style=social&label=Star) |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) | arXiv | 2026-09 | — |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) | arXiv | 2026-08 | — |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) | arXiv | 2026-08 | — |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) | arXiv | 2026-07 | — |
| [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://arxiv.org/abs/2608.06939) | [TIP](https://doi.org/10.1109/tip.2026.3715751) | 2026-07 | [GitHub](https://github.com/fanamber831/DCMPC-Net) |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) | ECCV | 2026-06 | — |
| [**Degradation-Resistant Infrared-Visible Image Fusion With Auto-Generated Textual Objectives and Embedded Contrastive Learning**](https://openalex.org/works/W7161578262) | [T-ITS](https://doi.org/10.1109/tits.2026.3691773) | 2026-05* | [GitHub](https://github.com/wyhlaowang/AutoFuse)<br>![Stars](https://img.shields.io/github/stars/wyhlaowang/AutoFuse.svg?style=social&label=Star) |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| [**EvoIR-Agent: Self-Evolving Image Restoration Agentic System via Experience-Driven Learning**](https://arxiv.org/abs/2605.22208) | arXiv | 2026-05 | [Project](https://github.com/rightleft-123/EvoIRAgent) |
| [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) | arXiv | 2026-05 | [GitHub](https://github.com/PolyU-VCLab/GGT-100K) |
| [**Leveraging Multimodal Large Language Models for All-in-One Image Restoration via a Mixture of Frequency Experts**](https://arxiv.org/abs/2605.11444) | arXiv | 2026-05 | — |
| [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) | NeurIPS | 2026-05 | [GitHub](https://github.com/xsyshuishui/Opera) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) † | AAAI 2027 (accepted) | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**RIRF: Reasoning Image Restoration Framework**](https://arxiv.org/abs/2604.09511) | arXiv | 2026-04 | — |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) *restorer* | arXiv | 2026-03 | — |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| [**QUSR: Quality-Aware and Uncertainty-Guided Image Super-Resolution Diffusion Model**](https://arxiv.org/abs/2603.09125) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11463743) | 2026-03 | [GitHub](https://github.com/oTvTog/QUSR) |
| [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/saic-fi/RAR) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) | arXiv | 2026-02 | — |
| [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://arxiv.org/abs/2601.02763) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38284) | 2026-01 | [GitHub](https://github.com/House-yuyu/ClearAIR) |
| [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) *restorer* | CVPR | 2025-12 | [Project](https://github.com/lwq20020127/UARE) |
| [**FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_FAPE-IR_Frequency-Aware_Planning_and_Execution_Framework_for_All-in-One_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2025-11 | [GitHub](https://github.com/Programmergg/FAPE-IR) |
| [**Zero-Reference Joint Low-Light Enhancement and Deblurring via Visual Autoregressive Modeling with VLM-Derived Modulation**](https://arxiv.org/abs/2511.18591) | [AAAI](https://doi.org/10.1609/aaai.v40i5.37363) | 2025-11 | [Project](https://github.com/LowLevelAI/VAR-LIDE) |
| [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://arxiv.org/abs/2508.16881) | [TIP](https://doi.org/10.1109/tip.2026.3690324) | 2025-08 | [GitHub](https://github.com/Feecuin/AWM-Fuse) |
| [**VLM-Augmented Degradation Modeling for Image Restoration Under Adverse Weather Conditions**](https://arxiv.org/abs/2511.16998) | [ICAC](https://doi.org/10.1109/icac65379.2025.11196306) | 2025-08 | — |
| [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) *secondary* | NeurIPS | 2025-07 | [GitHub](https://github.com/taco-group/4KAgent)<br>![Stars](https://img.shields.io/github/stars/taco-group/4KAgent.svg?style=social&label=Star) |
| [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://openaccess.thecvf.com/content/CVPR2026F/html/Sun_Adapting_Large_VLMs_with_Iterative_and_Manual_Instructions_for_Generative_CVPRF_2026_paper.html) · VLM-IMI | CVPR Findings | 2025-07 | [GitHub](https://github.com/sunxiaoran01/VLM-IMI) |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://d-nb.info/1375409638/34) | [VisIntell](https://doi.org/10.1007/s44267-025-00083-0) | 2025-07 | [Project](https://github.com/wangzrk/DehazeMamba) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) | WACV | 2025-07 | — |
| [**SurgVisAgent: Multimodal Agentic Model for Versatile Surgical Visual Enhancement**](https://arxiv.org/abs/2507.02252) | arXiv | 2025-07 | — |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) *restorer* | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1) |
| [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) *secondary* | CVPR | 2025-04 | [GitHub](https://github.com/LYL1015/JarvisIR) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) | arXiv | 2025-04 | — |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) *secondary* | CVPR | 2025-03 | — |
| [**Multi-Agent Image Restoration**](https://arxiv.org/abs/2503.09403) · MAIR *secondary* | [IJCV](https://doi.org/10.1007/s11263-026-02792-5) | 2025-03 | — |
| [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) · PURE *restorer* | ICCV | 2025-03 | [GitHub](https://github.com/nonwhy/PURE) |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://openalex.org/works/W4408223246) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3545795) | 2025-03 | — |
| [**Low-Light Image Enhancement via Generative Perceptual Priors**](https://arxiv.org/abs/2412.20916) · GPP-LLIE | [AAAI](https://doi.org/10.1609/aaai.v39i10.33168) | 2024-12 | [GitHub](https://github.com/LowLevelAI/GPP-LLIE) |
| [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) · AgenticIR *secondary* | ICLR | 2024-10 | [GitHub](https://github.com/Kaiwen-Zhu/AgenticIR) |
| [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://arxiv.org/abs/2410.16095) | [MMAsia](https://doi.org/10.1145/3696409.3700178) | 2024-10 | [GitHub](https://github.com/wangzrk/LMHaze)<br>![Stars](https://img.shields.io/github/stars/wangzrk/LMHaze.svg?style=social&label=Star) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) *secondary* | NeurIPS | 2024-07 | — |
| [**Training-Free Large Model Priors for Multiple-in-One Image Restoration**](https://arxiv.org/abs/2407.13181) | arXiv | 2024-07 | — |
| [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) | ECCV | 2024-07 | [GitHub](https://github.com/IntMeGroup/UniProcessor) |
| [**PromptFix: You Prompt and We Fix the Photo**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/468c9ec4215e05b6488ac307d377662e-Abstract-Conference.html) *secondary* | NeurIPS | 2024-05 | [GitHub](https://github.com/yeates/PromptFix) |
| [**XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1755_ECCV_2024_paper.php) *secondary* | ECCV | 2024-03 | [GitHub](https://github.com/quyp2000/XPSR) |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) | arXiv | 2024-01 | — |
| [**Language-driven All-in-one Adverse Weather Removal**](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_Language-driven_All-in-one_Adverse_Weather_Removal_CVPR_2024_paper.html) · LDR | CVPR | 2023-12 | [GitHub](https://github.com/noxsine/LDR)<br>![Stars](https://img.shields.io/github/stars/noxsine/LDR.svg?style=social&label=Star) |
| [**Image Super-Resolution with Text Prompt Diffusion**](https://arxiv.org/abs/2311.14282) | arXiv | 2023-11 | [Project](https://github.com/zhengchen1999/PromptSR) |

[↑ Browse](#top)

<a id="task-prompts"></a>

#### 2.2.3 Task and degradation prompts · 48

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Blind One-to-Any Image Restoration via a Degradation-Aligned Feature Frame**](https://arxiv.org/abs/2612.17964) | arXiv | 2026-12 | — |
| [**FourRestore: Exploring Lightweight Architectures for Composite Image Restoration**](https://arxiv.org/abs/2612.13873) | WVAQ @ WACV 2027 (accepted) | 2026-12 | — |
| [**SHARP: A Self-Improving Hyperspectral Agent for Restoration and Planning**](https://arxiv.org/abs/2612.07138) | arXiv | 2026-12 | [GitHub](https://github.com/ZhehuiWu/SHARP)<br>![Stars](https://img.shields.io/github/stars/ZhehuiWu/SHARP.svg?style=social&label=Star) |
| [**Rethinking Underwater Image Enhancement: Learning through Text-Guided Degradation Curriculum**](https://arxiv.org/abs/2610.29569) | arXiv | 2026-10 | [Project](https://github.com/ANTIT-Pixel/Rethinking-Underwater-Image-Enhancement) |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://doi.org/10.55092/aias20260008) | AIAS | 2026-09 | — |
| [**TAIR: Text-Guided Adaptive Prompt Refinement for Coarse-to-Fine all-in-One Medical Image Restoration**](https://openalex.org/works/W7214276352) | [MICCAI](https://doi.org/10.1007/978-3-032-38179-8_52) | 2026-09 | — |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) | arXiv | 2026-08 | — |
| [**DiffCVE: Diffusion-based Compressed Video Enhancement**](https://arxiv.org/abs/2607.07195) | arXiv | 2026-07 | [GitHub](https://github.com/wqmaker/DiffCVE)<br>![Stars](https://img.shields.io/github/stars/wqmaker/DiffCVE.svg?style=social&label=Star) |
| [**RTE-FM-Dehazer: Radiative Transfer Equation Inspired Flow Matching for Real-World Image Dehazing**](https://eccv.ecva.net/virtual/2026/poster/4242) | ECCV | 2026-07 | [GitHub](https://github.com/vincentweikey/RTE-FM-Dehazer)<br>![Stars](https://img.shields.io/github/stars/vincentweikey/RTE-FM-Dehazer.svg?style=social&label=Star) |
| [**All-In-One medical image restoration via Text-Guided prompting and Dual-Domain modeling**](https://openalex.org/works/W7164741797) | [Information Fusion](https://doi.org/10.1016/j.inffus.2026.104558) | 2026-06* | [GitHub](https://github.com/gluucose/UniMedIR)<br>![Stars](https://img.shields.io/github/stars/gluucose/UniMedIR.svg?style=social&label=Star) |
| [**InstantRetouch: Efficient and High-Fidelity Instruction-Guided Image Retouching with Bilateral Space**](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_InstantRetouch_Efficient_and_High-Fidelity_Instruction-Guided_Image_Retouching_with_Bilateral_Space_CVPR_2026_paper.html) | CVPR | 2026-06 | [GitHub](https://github.com/OpenImagingLab/InstantRetouch)<br>![Stars](https://img.shields.io/github/stars/OpenImagingLab/InstantRetouch.svg?style=social&label=Star) |
| [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) | arXiv | 2026-04 | [GitHub](https://github.com/yc-cui/LLaRS) |
| [**CDSM-Net: Mixed Degradation-Aware Image Restoration via Vision–Language Guidance and Multi-Label Semantic Modulation**](https://ieeexplore.ieee.org/ielx8/6287639/11323511/11455055.pdf?arnumber=11455055) | [IEEE Access](https://doi.org/10.1109/access.2026.3677023) | 2026-03 | — |
| [**Real-world unified denoising for multi-organ fast MRI: a large-scale prospective validation**](https://www.nature.com/articles/s41746-026-02548-y) | npj Digital Medicine | 2026-03 | [GitHub](https://github.com/cgqzsyc/Real-world_MRI_Denoising) |
| [**Edit2Restore: Few-Shot Image Restoration via Parameter-Efficient Adaptation of Pre-trained Editing Models**](https://arxiv.org/abs/2601.03391) | LoViF @ ECCV 2026 (accepted) | 2026-01 | [GitHub](https://github.com/makinyilmaz/Edit2Restore) |
| [**Text Controllable PET Image Denoising**](https://arxiv.org/abs/2601.20990) | [SPIE](https://doi.org/10.1117/12.3085804) | 2026-01 | — |
| [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) | arXiv | 2025-11 | [GitHub](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs) |
| [**UniSER: A Foundation Model for Unified Soft Effects Removal**](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_UniSER_A_Foundation_Model_for_Unified_Soft_Effects_Removal_CVPR_2026_paper.html) | CVPR | 2025-11 | [Data](https://github.com/Evergreen0929/UniSER-Datasets) |
| [**Zero-Shot Video Deraining with Video Diffusion Models**](https://openaccess.thecvf.com/content/WACV2026/html/Varanka_Zero-Shot_Video_Deraining_with_Video_Diffusion_Models_WACV_2026_paper.html) | WACV | 2025-11 | [GitHub](https://github.com/tvaranka/ZSVD)<br>![Stars](https://img.shields.io/github/stars/tvaranka/ZSVD.svg?style=social&label=Star) |
| [**A VLM guided network coupling degradation modeling for degradation aware infrared and visible image fusion**](https://www.nature.com/articles/s41598-026-38181-8) · VGDCFusion | Scientific Reports | 2025-10 | [GitHub](https://github.com/Lmmh058/VGDCFusion)<br>![Stars](https://img.shields.io/github/stars/Lmmh058/VGDCFusion.svg?style=social&label=Star) |
| [**PixTalk: Controlling Photorealistic Image Processing and Editing with Language**](https://openaccess.thecvf.com/content/ICCV2025/html/Conde_PixTalk_Controlling_Photorealistic_Image_Processing_and_Editing_with_Language_ICCV_2025_paper.html) | ICCV | 2025-10 | [Project](https://github.com/mv-lab/pixtalk) |
| [**Dual-Domain Perspective on Degradation-Aware Fusion: A VLM-Guided Robust Infrared and Visible Image Fusion Framework**](https://arxiv.org/abs/2509.05000) | [Infrared Physics &amp; Technology](https://doi.org/10.1016/j.infrared.2026.106561) | 2025-09 | — |
| [**Fidelity-Preserving Enhancement of Ptychography with Foundational Text-to-Image Models**](https://arxiv.org/abs/2509.04513) | [Optica](https://doi.org/10.1364/optica.579456) | 2025-09 | [GitHub](https://github.com/AdvancedPhotonSource/aether)<br>![Stars](https://img.shields.io/github/stars/AdvancedPhotonSource/aether.svg?style=social&label=Star) |
| [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://openaccess.thecvf.com/content/CVPR2026F/html/Sun_Adapting_Large_VLMs_with_Iterative_and_Manual_Instructions_for_Generative_CVPRF_2026_paper.html) · VLM-IMI | CVPR Findings | 2025-07 | [GitHub](https://github.com/sunxiaoran01/VLM-IMI) |
| [**UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html) | CVPR | 2025-07 | — |
| [**CT-MIE: Computed Tomography Multi-Task Image Enhancement via Vision-Language Model**](https://openalex.org/works/W4415707877) | [ICME](https://doi.org/10.1109/icme59968.2025.11209378) | 2025-06 | [Project](https://github.com/zyc-123/CT-MIE) |
| [**A Preliminary Study on GPT-Image Generation Model for Image Restoration**](https://arxiv.org/abs/2505.05621) | [ICME](https://doi.org/10.1109/ICME66108.2026.11791466) | 2025-05 | [Project](https://github.com/noxsine/GPT_Restoration) |
| [**Degradation-Aware Feature Perturbation for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Degradation-Aware_Feature_Perturbation_for_All-in-One_Image_Restoration_CVPR_2025_paper.html) · DFPIR | CVPR | 2025-05 | [GitHub](https://github.com/TxpHome/DFPIR)<br>![Stars](https://img.shields.io/github/stars/TxpHome/DFPIR.svg?style=social&label=Star) |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**Lumina-OmniLV: A Unified Multimodal Framework for General Low-Level Vision**](https://arxiv.org/abs/2504.04903) | [ECCV](https://doi.org/10.1007/978-3-032-37041-9_22) | 2025-04 | [GitHub](https://github.com/Andrew0613/Lumina-Omnilv) |
| [**Robust Fusion Controller: Degradation-Aware Image Fusion with Fine-Grained Language Instructions**](https://arxiv.org/abs/2504.05795) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38240) | 2025-04 | [GitHub](https://github.com/HaoZhang1018/RFC)<br>![Stars](https://img.shields.io/github/stars/HaoZhang1018/RFC.svg?style=social&label=Star) |
| [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) | NeurIPS | 2025-03 | [GitHub](https://github.com/Linfeng-Tang/ControlFusion) |
| [**InstructRestore: Region-Customized Image Restoration with Human Instructions**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3fb97beb678a1c46bf25f40b3a8c6f98-Abstract-Conference.html) | NeurIPS | 2025-03 | [GitHub](https://github.com/shuaizhengliu/InstructRestore) |
| [**MMAIF: Multi-task and Multi-degradation All-in-One for Image Fusion with Language Guidance**](https://openaccess.thecvf.com/content/ICCV2025/html/Cao_MMAIF_Multi-task_and_Multi-degradation_All-in-One_for_Image_Fusion_with_Language_ICCV_2025_paper.html) | ICCV | 2025-03 | [Project](https://github.com/294coder/MMAIF) |
| [**Prompt-Guided Region-Adaptive Enhancement for Aesthetic Low-Light Imaging**](https://arxiv.org/abs/2503.08276) · PromptLNet | [PRCV](https://doi.org/10.1007/978-981-95-5702-8_37) | 2025-03 | — |
| [**UniCoRN: Latent Diffusion-based Unified Controllable Image Restoration Network across Multiple Degradations**](https://openaccess.thecvf.com/content/WACV2026/html/Mandal_UniCoRN_Latent_Diffusion-based_Unified_Controllable_Image_Restoration_Network_across_Multiple_WACV_2026_paper.html) | WACV | 2025-03 | [Project](https://github.com/unc-vcail/unicorn) |
| [**TSCnet: A Text-driven Semantic-level Controllable Framework for Customized Low-Light Image Enhancement**](https://arxiv.org/abs/2503.08168) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2025.129509) | 2025-01* | [Project](https://miaorain.github.io/lowlight09.github.io/) |
| [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://www.researchsquare.com/article/rs-5715761/latest.pdf) | [TVC](https://doi.org/10.1007/s00371-026-04362-9) | 2024-12 | [GitHub](https://github.com/QianfengY/TVI-Derain) |
| [**Adaptive multi-modal prompting for universal image restoration amidst diverse degradations**](https://www.researchsquare.com/article/rs-5387523/latest.pdf) | [TVC](https://doi.org/10.1007/s00371-025-04023-3) | 2024-11 | [GitHub](https://github.com/buuzhangsen/AM-PromptIR)<br>![Stars](https://img.shields.io/github/stars/buuzhangsen/AM-PromptIR.svg?style=social&label=Star) |
| [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://arxiv.org/abs/2411.15922) | [TGRS](https://doi.org/10.1109/tgrs.2026.3660506) | 2024-11 | [GitHub](https://github.com/chingheng0808/PromptHSI) |
| [**OneRestore: A universal restoration framework for composite degradation**](https://arxiv.org/abs/2407.04621) | [ECCV](https://doi.org/10.1007/978-3-031-72655-2_15) | 2024-07 | [GitHub](https://github.com/gy65896/OneRestore) |
| [**Referring flexible image restoration**](https://arxiv.org/abs/2404.10342) | [ESWA](https://doi.org/10.1016/j.eswa.2025.126857) | 2024-04 | [Project](https://github.com/GuanRunwei/FIR-CP) |
| [**Text-IF: Leveraging Semantic Text Guidance for Degradation-Aware and Interactive Image Fusion**](https://openaccess.thecvf.com/content/CVPR2024/html/Yi_Text-IF_Leveraging_Semantic_Text_Guidance_for_Degradation-Aware_and_Interactive_Image_CVPR_2024_paper.html) | CVPR | 2024-03 | [GitHub](https://github.com/XunpengYi/Text-IF)<br>![Stars](https://img.shields.io/github/stars/XunpengYi/Text-IF.svg?style=social&label=Star) |
| [**InstructIR: High-Quality Image Restoration Following Human Instructions**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5238_ECCV_2024_paper.php) | ECCV | 2024-01 | [GitHub](https://github.com/mv-lab/InstructIR) |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) | arXiv | 2024-01 | — |
| [**SPIRE: Semantic Prompt-Driven Image Restoration**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5700_ECCV_2024_paper.php) | ECCV | 2023-12 | [Project](https://chenyangqiqi.github.io/tip) |
| [**Textual Prompt Guided Image Restoration**](https://arxiv.org/abs/2312.06162) · TextPromptIR | [EAAI](https://doi.org/10.1016/j.engappai.2025.110981) | 2023-12 | [GitHub](https://github.com/MoTong-AI-studio/TextPromptIR)<br>![Stars](https://img.shields.io/github/stars/MoTong-AI-studio/TextPromptIR.svg?style=social&label=Star) |
| [**Image Super-Resolution with Text Prompt Diffusion**](https://arxiv.org/abs/2311.14282) | arXiv | 2023-11 | [Project](https://github.com/zhengchen1999/PromptSR) |

[↑ Browse](#top)

<a id="quality"></a>

### 2.3 Quality Evaluator

How good is a restoration? A quality signal can guide training or compare candidates at inference. Standalone assessment models are listed separately.

[Assessment models (supporting)](#assessment) · [Training losses and data selection](#losses) · [Rewards in training](#rewards) · [Selection and feedback at inference](#feedback)

<a id="assessment"></a>

#### 2.3.1 Assessment models (supporting) · 99

**2026**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) | arXiv | 2026-12 | — |
| [**Boosting Continual Blind Image Quality Assessment with Distribution-Guided Mixture-of-Experts Adapters**](https://arxiv.org/abs/2612.24309) | arXiv | 2026-12 | — |
| [**Make blind image quality assessment versatile via learning text-general prompts and dataset-specific prototypes**](https://arxiv.org/abs/2612.22295) | arXiv | 2026-12 | — |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) | arXiv | 2026-11 | — |
| [**Do Underwater Image Quality Metrics Agree with Human Perception? A Benchmark with Human Choices, Simple Edits and Generative Drift**](https://arxiv.org/abs/2611.18429) | WVAQ @ WACV 2027 (accepted) | 2026-11 | [GitHub](https://github.com/TrustUIQA/TrustUIQA)<br>![Stars](https://img.shields.io/github/stars/TrustUIQA/TrustUIQA.svg?style=social&label=Star) |
| [**HIFC-IQA: Train-Free Cross-Domain Image Quality Assessment via Dual-Process Cognition**](https://neurips.cc/virtual/2026/poster/149761) | NeurIPS | 2026-11 | [GitHub](https://github.com/Hitly3015/HIFC-IQA) |
| [**Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit**](https://arxiv.org/abs/2611.22564) | arXiv | 2026-11 | — |
| [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/agentic-ct-iqa) |
| [**NightIQA: A Comprehensive Dataset and Benchmark for MLLM-Based Nighttime Image Quality Assessment**](https://arxiv.org/abs/2611.04811) | WACV 2027 (accepted) | 2026-11 | — |
| [**Zero-Shot Benchmarking of Unified Multimodal Models for Shallow-Water UAV Image Distortion Assessment and Restoration**](https://arxiv.org/abs/2611.09740) | arXiv | 2026-11 | — |
| [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) | arXiv | 2026-10 | [GitHub](https://github.com/lolo123-123/VGCap) |
| [**Explicit Regional Representations For Video Quality Assessment**](https://arxiv.org/abs/2610.36978) | arXiv | 2026-10 | — |
| [**Of Chains and Gains: What Reinforcement Learning changes on Reasoning-based Image Quality Assessment**](https://arxiv.org/abs/2610.33203) | arXiv | 2026-10 | — |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) | arXiv | 2026-10 | — |
| [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) | arXiv | 2026-10 | [GitHub](https://github.com/dhryougit/Hallucination-Assessment)<br>![Stars](https://img.shields.io/github/stars/dhryougit/Hallucination-Assessment.svg?style=social&label=Star) |
| [**An Evolutionary Agentic Approach for Open-ended Image Quality Perception**](https://arxiv.org/abs/2609.22942) | arXiv | 2026-09 | [Project](https://github.com/2kxx/PACE) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) | arXiv | 2026-09 | — |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**Bridging Adversarial and Collaborative Learning for AI-Generated Image Quality Assessment**](https://arxiv.org/abs/2608.24372) | [TIP](https://doi.org/10.1109/TIP.2026.3728608) | 2026-08 | [GitHub](https://github.com/LQAMEI/ACL-IQA)<br>![Stars](https://img.shields.io/github/stars/LQAMEI/ACL-IQA.svg?style=social&label=Star) |
| [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) | AAAI 2027 (accepted) | 2026-08 | [GitHub](https://github.com/jyfu-vcl/CodecArena_public) |
| [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) | arXiv | 2026-08 | [GitHub](https://github.com/jzhws/LLaVA-Assessor) |
| [**MR-IQA-2: Faithful Image Quality Reflection via Fine-Grained Credit Assignment**](https://arxiv.org/abs/2608.18579) | arXiv | 2026-08 | [GitHub](https://github.com/RobinY99/MR-IQA-2) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) | arXiv | 2026-08 | — |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://proceedings.mlr.press/v306/li26ff.html) | ICML | 2026-07 | — |
| [**CompressedVQA-AEV: Full-Reference and No-Reference Quality Assessment Models for Asymmetric Encoded Videos**](https://arxiv.org/abs/2607.04606) | arXiv | 2026-07 | [Project](https://github.com/sunwei925/CompressedVQA-AEV) |
| [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) | arXiv | 2026-07 | [GitHub](https://github.com/sunwei925/DroneIQA-VLE) |
| [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) | ECCV | 2026-07 | [GitHub](https://github.com/zibuyu-02/IQA-T1) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://arxiv.org/abs/2607.16742) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3716410) | 2026-07 | — |
| [**Scientific Image Quality Assessment via Multi-modal Retrieval-Augmented Generation**](https://arxiv.org/abs/2609.19634) | [ICMEW](https://doi.org/10.1109/icmew69720.2026.11720711) | 2026-07 | [Data](https://huggingface.co/datasets/SIQA/TrainSet) |
| [**SpatialQ: Understanding 3D Gaussian Splatting Scene Quality via Visual-based MLLM**](https://arxiv.org/abs/2607.26595) | arXiv | 2026-07 | — |
| [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://arxiv.org/abs/2606.07938) | [QoMEX](https://doi.org/10.1109/qomex69967.2026.11618383) | 2026-06 | [GitHub](https://github.com/swarna96/DAL-PCQA) |
| [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://arxiv.org/abs/2606.16799) | [ICME](https://doi.org/10.1109/ICME66108.2026.11790760) | 2026-06 | [GitHub](https://github.com/YMlinfeng/MST-CLIPIQA) |
| [**Learning Where to Look and How to Judge: Resolution-agnostic Image Quality Assessment with Quality-aware Saliency**](https://openaccess.thecvf.com/content/CVPR2026/html/Gedik_Learning_Where_to_Look_and_How_to_Judge_Resolution-agnostic_Image_CVPR_2026_paper.html) | CVPR | 2026-06 | [GitHub](https://github.com/hakan-emre-gedik/ReLIQS) |
| [**LEIQ-Assessor: Multi-dimensional Quality Assessment of Low-light Enhanced Images via Multi-task Learning**](https://arxiv.org/abs/2606.29752) | [QoMEX](https://doi.org/10.1109/qomex69967.2026.11618385) | 2026-06 | [GitHub](https://github.com/sunwei925/LEIQ-Assessor) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) | arXiv | 2026-06 | — |
| [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) | NeurIPS | 2026-06 | [GitHub](https://github.com/narthchin/Tool-IQA) |
| [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) | NeurIPS | 2026-06 | [GitHub](https://github.com/nianbai006/SDG) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) | arXiv | 2026-05 | — |
| [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) | CVPRW | 2026-05 | [GitHub](https://github.com/yousranb/CT-DEGRADBENCH) |
| [**Employing Vision-Language Models for Face Image Quality Assessment**](https://arxiv.org/abs/2605.17489) | [FG](https://doi.org/10.1109/fg67764.2026.11557013) | 2026-05 | [GitHub](https://github.com/ThEnded32/VLM4FIQA)<br>![Stars](https://img.shields.io/github/stars/ThEnded32/VLM4FIQA.svg?style=social&label=Star) |
| [**EvaNet: Toward More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://arxiv.org/abs/2604.02896) | [TPAMI](https://doi.org/10.1109/tpami.2026.3681958) | 2026-04 | [Project](https://github.com/AWCXV/EvaNet) |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) | arXiv | 2026-04 | — |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) | AAAI 2027 (accepted) | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Zhang_Redefining_Quality_Criteria_and_Distance-Aware_Score_Modeling_for_Image_Editing_CVPRW_2026_paper.html) | CVPRW | 2026-04 | — |
| [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) | arXiv | 2026-04 | [GitHub](https://github.com/wesar1/UniEditBench) |
| [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/ChonghuinanWang/CREval)<br>![Stars](https://img.shields.io/github/stars/ChonghuinanWang/CREval.svg?style=social&label=Star) |
| [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) | ECCV | 2026-03 | [GitHub](https://github.com/IntMeGroup/EditHF) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://arxiv.org/abs/2603.19775) | [Displays](https://doi.org/10.1016/j.displa.2026.103494) | 2026-03 | — |
| [**ME-IQA: Memory-Enhanced Image Quality Assessment via Re-Ranking**](https://eccv.ecva.net/virtual/2026/poster/4785) | ECCV | 2026-03 | — |
| [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) | arXiv | 2026-03 | [GitHub](https://github.com/YuxuanJJ/Q-Tacit) |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) | CVPR | 2026-03 | [Project](https://github.com/lizhuangzi/R4-CGQA) |
| [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) | CVPR | 2026-03 | [Data](https://github.com/shreshthsaini/Beyond8Bits) |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://arxiv.org/abs/2602.03558) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3734768) | 2026-02 | — |
| [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) | CVPR | 2026-02 | [GitHub](https://github.com/FluoCLIP/FluoCLIP) |
| [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) | arXiv | 2026-02 | [GitHub](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge)<br>![Stars](https://img.shields.io/github/stars/mllmasajudge-anonymous/MLLM-as-a-Judge.svg?style=social&label=Star) |
| [**Enhancing Image Quality Assessment Ability of LMMs via Retrieval-Augmented Generation**](https://arxiv.org/abs/2601.08311) | [ICME](https://doi.org/10.1109/ICME66108.2026.11790775) | 2026-01 | [GitHub](https://github.com/ZedFu/IQARAG)<br>![Stars](https://img.shields.io/github/stars/ZedFu/IQARAG.svg?style=social&label=Star) |
| [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) | arXiv | 2026-01 | [GitHub](https://github.com/aba122/Q-Hawkeye) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) | NeurIPS | 2026-01 | — |
| [**QualiRAG: Retrieval-Augmented Generation for Visual Quality Understanding**](https://arxiv.org/abs/2601.18195) | arXiv | 2026-01 | [Project](https://github.com/clh124/QualiRAG) |
| [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://arxiv.org/abs/2601.02918) | [ECCV](https://doi.org/10.1007/978-3-032-37026-6_34) | 2026-01 | [GitHub](https://github.com/EthanLiang99/Zoom-IQA) |

**2025**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) | arXiv | 2025-11 | [GitHub](https://github.com/itu-biai/medsiglip-ldct-iqa) |
| [**Revisiting MLLM Based Image Quality Assessment: Errors and Remedy**](https://arxiv.org/abs/2511.07812) | [AAAI](https://doi.org/10.1609/aaai.v40i11.37908) | 2025-11 | [GitHub](https://github.com/2kxx/Q-Scorer) |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) | arXiv | 2025-09 | — |
| [**CLIP-DQA V2: Exploring CLIP for Dehazed Image Quality Assessment From a Fragment-Level Perspective**](https://openalex.org/works/W7083289874) | [IEEE SPL](https://doi.org/10.1109/lsp.2025.3615082) | 2025-09* | — |
| [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/TIGER-AI-Lab/EditReward)<br>![Stars](https://img.shields.io/github/stars/TIGER-AI-Lab/EditReward.svg?style=social&label=Star) |
| [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/TianyuCodings/EdiVal) |
| [**Parameter-Efficient Adaptation of mPLUG-Owl2 via Pixel-Level Visual Prompts for NR-IQA**](https://arxiv.org/abs/2509.03494) | arXiv | 2025-09 | [GitHub](https://github.com/yahya-ben/mplug2-vp-for-nriqa) |
| [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) | WACV | 2025-09 | [GitHub](https://github.com/drkkgy/NR_IQA_AGM) |
| [**Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/bytedance/EvoQuality) |
| [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://arxiv.org/abs/2508.14475) | [AAAI](https://doi.org/10.1609/aaai.v40i11.37846) | 2025-08 | [GitHub](https://github.com/sxfly99/FGResQ) |
| [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) | ICML | 2025-08 | [GitHub](https://github.com/xiao-mi-d/Q-CLIP) |
| [**Refine-IQA: Multi-Stage Reinforcement Finetuning for Perceptual Image Quality Assessment**](https://arxiv.org/abs/2508.03763) | [AAAI](https://doi.org/10.1609/aaai.v40i27.39387) | 2025-08 | [GitHub](https://github.com/jzhws/VisualQualityAssessment-RL-Trainer) |
| [**Segmenting and Understanding: Region-aware Semantic Attention for Fine-grained Image Quality Assessment with Large Language Models**](https://arxiv.org/abs/2508.07818) | arXiv | 2025-08 | — |
| [**Hallucination Score: Towards Mitigating Hallucinations in Generative Image Super-Resolution**](https://arxiv.org/abs/2507.14367) | arXiv | 2025-07 | — |
| [**BPCLIP: A Bottom-up Image Quality Assessment from Distortion to Semantics Based on CLIP**](https://arxiv.org/abs/2506.17969) | [ICME](https://doi.org/10.1109/icme59968.2025.11209992) | 2025-06 | — |
| [**Q-Ponder: A Unified Training Pipeline for Reasoning-based Visual Quality Assessment**](https://arxiv.org/abs/2506.05384) | arXiv | 2025-06 | [Project](https://github.com/vivoCameraResearch/Q-Ponder) |
| [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://arxiv.org/abs/2506.18564) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38285) | 2025-06 | [GitHub](https://github.com/xuanyuzhang21/VQ-Insight) |
| [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) | NeurIPS | 2025-05 | [GitHub](https://github.com/PKU-YuanGroup/ImgEdit) |
| [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) | ICCV | 2025-05 | [GitHub](https://github.com/aimagelab/DICE) |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://arxiv.org/abs/2504.11733) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3657415) | 2025-04 | — |
| [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) | arXiv | 2025-04 | [GitHub](https://github.com/yeppp27/Q-Adapt) |
| [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://arxiv.org/abs/2502.01707) | [ISCAS](https://doi.org/10.1109/ISCAS56072.2025.11043366) | 2025-02 | [GitHub](https://github.com/JunFu1995/CLIP-DQA) |
| [**Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution**](https://openaccess.thecvf.com/content/CVPR2025/html/You_Teaching_Large_Language_Models_to_Regress_Accurate_Image_Quality_Scores_CVPR_2025_paper.html) | CVPR | 2025-01 | [GitHub](https://github.com/zhiyuanyou/DeQA-Score) |

**2024 and earlier**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Dog-IQA: Standard-guided Zero-shot MLLM for Mix-grained Image Quality Assessment**](https://arxiv.org/abs/2410.02505) | arXiv | 2024-10 | [Project](https://github.com/Kai-Liu001/Dog-IQA) |
| [**CLIP-AGIQA: Boosting the Performance of AI-Generated Image Quality Assessment with CLIP**](https://arxiv.org/abs/2408.15098) | [ICPR](https://doi.org/10.1007/978-3-031-78125-4_4) | 2024-08 | [GitHub](https://github.com/wzczc/CLIP-AGIQA) |
| [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) | arXiv | 2024-06 | [GitHub](https://github.com/zht8506/UniQA) |
| [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://arxiv.org/abs/2405.18842) | [TIP](https://doi.org/10.1109/tip.2025.3639998) | 2024-05 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) | arXiv | 2024-03 | [GitHub](https://github.com/miccunifi/QualiCLIP) |
| [**Q-Bench+: A Benchmark for Multi-Modal Foundation Models on Low-Level Vision From Single Images to Pairs**](https://arxiv.org/abs/2402.07116) | [TPAMI](https://doi.org/10.1109/tpami.2024.3445770) | 2024-02 | [GitHub](https://github.com/Q-Future/Q-Bench)<br>![Stars](https://img.shields.io/github/stars/Q-Future/Q-Bench.svg?style=social&label=Star) |
| [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) | ECCV | 2023-12 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels**](https://proceedings.mlr.press/v235/wu24ah.html) | ICML | 2023-12 | [GitHub](https://github.com/Q-Future/Q-Align) |
| [**Q-Instruct: Improving Low-Level Visual Abilities for Multi-Modality Foundation Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Q-Instruct_Improving_Low-level_Visual_Abilities_for_Multi-modality_Foundation_Models_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/Q-Future/Q-Instruct) |
| [**Q-Bench: A Benchmark for General-Purpose Foundation Models on Low-level Vision**](https://iclr.cc/virtual/2024/poster/19616) | ICLR | 2023-09 | [GitHub](https://github.com/Q-Future/Q-Bench)<br>![Stars](https://img.shields.io/github/stars/Q-Future/Q-Bench.svg?style=social&label=Star) |
| [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) | CVPR | 2023-03 | [GitHub](https://github.com/zwx8981/LIQE) |
| [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) | CVPR | 2023-03 | [GitHub](https://github.com/google-research/google-research/tree/master/vila) |
| [**Exploring CLIP for Assessing the Look and Feel of Images**](https://arxiv.org/abs/2207.12396) | [AAAI](https://doi.org/10.1609/aaai.v37i2.25353) | 2022-07 | [GitHub](https://github.com/IceClear/CLIP-IQA) |
| [**MUSIQ: Multi-Scale Image Quality Transformer**](https://openaccess.thecvf.com/content/ICCV2021/html/Ke_MUSIQ_Multi-Scale_Image_Quality_Transformer_ICCV_2021_paper.html) | ICCV | 2021-08 | [GitHub](https://github.com/google-research/google-research/tree/master/musiq)<br>![Stars](https://img.shields.io/github/stars/google-research/google-research.svg?style=social&label=Star) |
| [**Making a “Completely Blind” Image Quality Analyzer**](https://www.colorado.edu/lab/live/publications/mittal2013.pdf) | [SPL](https://doi.org/10.1109/LSP.2012.2227726) | 2012-11 | [Project](https://live.ece.utexas.edu/research/quality/niqe_release.zip) |

[↑ Browse](#top)

<a id="losses"></a>

#### 2.3.2 Training losses and data selection · 86

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Behavior-Aligned Embodied Visual Restoration for Vision-Language-Action Models in Smoke-Obscured Environments**](https://arxiv.org/abs/2612.10315) | arXiv | 2026-12 | [Project](https://github.com/QianfengY/SmokeVLA) |
| [**An Efficient Training Paradigm for Image Restoration via Improved Fréchet Loss**](https://arxiv.org/abs/2611.20805) | arXiv | 2026-11 | — |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) | arXiv | 2026-11 | — |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) | arXiv | 2026-11 | — |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) | arXiv | 2026-11 | — |
| [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) | NeurIPS | 2026-11 | [GitHub](https://github.com/ChenDoubleJ/V2VFusion) |
| [**AstraSR: Real-World Thermal Super-Resolution with GPT-6 Astra**](https://arxiv.org/abs/2610.05910) | arXiv | 2026-10 | — |
| [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) ‡ | arXiv | 2026-10 | [GitHub](https://github.com/vivo/BluePixel)<br>![Stars](https://img.shields.io/github/stars/vivo/BluePixel.svg?style=social&label=Star) |
| [**TGSR: Text-Grounded Diffusion for Faithful Image Super-Resolution**](https://arxiv.org/abs/2610.14281) | arXiv | 2026-10 | — |
| [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) † | arXiv | 2026-10 | [GitHub](https://github.com/dhryougit/Hallucination-Assessment) |
| [**After a Decade: Bringing Shadow Removal into the Real World with Agentic Training Data**](https://arxiv.org/abs/2609.38607) | arXiv | 2026-09 | — |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) | NeurIPS | 2026-09 | — |
| [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://arxiv.org/abs/2609.01148) | [ECCV](https://doi.org/10.1007/978-3-032-37490-5_32) | 2026-09 | [GitHub](https://github.com/DragonisCV/EyeControl) |
| [**EvoASF: Text guided evolutionary adaptive fusion for human preference aligned infrared visible image fusion**](https://openalex.org/works/W7214338450) | [Knowledge-Based Systems](https://doi.org/10.1016/j.knosys.2026.117087) | 2026-09* | — |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) | arXiv | 2026-08 | — |
| [**UBLLIE: Unified Backlight and Low-Light Image Enhancement**](https://arxiv.org/abs/2608.04429) | arXiv | 2026-08 | [Project](https://github.com/Yassmin-Yassin/UBLLIE) |
| [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://arxiv.org/abs/2612.14971) | [IoT-J](https://doi.org/10.1109/jiot.2026.3711070) | 2026-07* | [GitHub](https://github.com/liujianpu/PTFuse) |
| [**Text-Guided Zero-Shot Image Dehazing**](https://openalex.org/works/W7242009115) | [ICME](https://doi.org/10.1109/icme66108.2026.11791524) | 2026-07 | [GitHub](https://github.com/lizhangray/TGZID)<br>![Stars](https://img.shields.io/github/stars/lizhangray/TGZID.svg?style=social&label=Star) |
| [**Follow-Your-Preference++: Rethinking Preference Alignment for Image Inpainting**](https://arxiv.org/abs/2606.03216) | arXiv | 2026-06 | [GitHub](https://github.com/shenytzzz/Follow-Your-Preference)<br>![Stars](https://img.shields.io/github/stars/shenytzzz/Follow-Your-Preference.svg?style=social&label=Star) |
| [**InstantRetouch: Efficient and High-Fidelity Instruction-Guided Image Retouching with Bilateral Space**](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_InstantRetouch_Efficient_and_High-Fidelity_Instruction-Guided_Image_Retouching_with_Bilateral_Space_CVPR_2026_paper.html) | CVPR | 2026-06 | [GitHub](https://github.com/OpenImagingLab/InstantRetouch) |
| [**Language-Assisted Super-Resolution from Real-World Low-Resolution Patches**](https://arxiv.org/abs/2606.31363) | arXiv | 2026-06 | — |
| [**Degradation-Resistant Infrared-Visible Image Fusion With Auto-Generated Textual Objectives and Embedded Contrastive Learning**](https://openalex.org/works/W7161578262) | [T-ITS](https://doi.org/10.1109/tits.2026.3691773) | 2026-05* | [GitHub](https://github.com/wyhlaowang/AutoFuse) |
| [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) | arXiv | 2026-05 | [GitHub](https://github.com/PolyU-VCLab/GGT-100K) |
| [**Infrared and Visible Image Fusion With Language-Driven Loss and Knowledge Distillation**](https://openalex.org/works/W7160899277) | [TNNLS](https://doi.org/10.1109/tnnls.2026.3688448) | 2026-05 | [GitHub](https://github.com/wyhlaowang/LDFusion)<br>![Stars](https://img.shields.io/github/stars/wyhlaowang/LDFusion.svg?style=social&label=Star) |
| [**Leveraging Text-Modulated Semantic Guidance for Low-Light Endoscopic Image Enhancement**](https://openalex.org/works/W7161710849) | [TMI](https://doi.org/10.1109/tmi.2026.3694909) | 2026-05* | — |
| [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) | NeurIPS | 2026-05 | [GitHub](https://github.com/xsyshuishui/Opera) |
| [**VLM-driven fine-grained semantic regularization for low-light image enhancement**](https://openalex.org/works/W7160384015) | [Multimedia Systems](https://doi.org/10.1007/s00530-026-02307-9) | 2026-05 | [Project](https://github.com/zixuans98/LLIE-cmsr) |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2026-04 | — |
| [**Beyond Ground-Truth: Leveraging Image Quality Priors for Real-World Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Xiao_Beyond_Ground-Truth_Leveraging_Image_Quality_Priors_for_Real-World_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/fengyang1399-pixel/IQPIR)<br>![Stars](https://img.shields.io/github/stars/fengyang1399-pixel/IQPIR.svg?style=social&label=Star) |
| [**Diff-MEF: Cross-Modal Diffusion Framework With Text Prompts and Semantic Perception for Multi-Exposure Image Fusion**](https://openalex.org/works/W7140125290) | [TIP](https://doi.org/10.1109/tip.2026.3674682) | 2026-03* | [GitHub](https://github.com/hanna-xu/Diff-MEF) |
| [**QualiTeacher: Quality-Conditioned Pseudo-labeling for Real-World Image Restoration**](https://arxiv.org/abs/2603.08030) | [ECCV](https://doi.org/10.1007/978-3-032-37556-8_9) | 2026-03 | [GitHub](https://github.com/fengyang1399-pixel/QualiTeacher)<br>![Stars](https://img.shields.io/github/stars/fengyang1399-pixel/QualiTeacher.svg?style=social&label=Star) |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://openalex.org/works/W7134931111) | [Signal Processing](https://doi.org/10.1016/j.sigpro.2026.110590) | 2026-03* | — |
| [**DLPFusion: Natural Language Prompted Infrared and Visible Image Fusion in Drone Scenarios**](https://openalex.org/works/W7130364508) | [Mobile Networks and Applications](https://doi.org/10.1007/s11036-026-02495-8) | 2026-02 | — |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://arxiv.org/abs/2601.19129) | [ICASSP](https://doi.org/10.1109/ICASSP55912.2026.11462118) | 2026-01 | — |
| [**S3-CLIP: Video Super Resolution for Person-ReID**](https://arxiv.org/abs/2601.08807) | [WACVW](https://doi.org/10.1109/wacvw68408.2026.00174) | 2026-01 | [GitHub](https://github.com/TomasDelaney/S3-CLIP) |
| [**Noise-Resilient Low-Light Image Enhancement with CLIP Guidance and Pixel-Reordering Subsampling**](https://www.mdpi.com/2079-9292/14/24/4839) | Electronics | 2025-12 | — |
| [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://arxiv.org/abs/2511.10896) | [AAAI](https://doi.org/10.1609/aaai.v40i7.37451) | 2025-11 | [GitHub](https://github.com/Jiabo-Liu/CLIPPan) |
| [**On the Utility of Foundation Models for Fast MRI: Vision-Language-Guided Image Reconstruction**](https://arxiv.org/abs/2511.19641) | [Magn. Reson. Med.](https://doi.org/10.1002/mrm.70374) | 2025-11 | — |
| [**Learning an Image Editing Model without Image Editing Pairs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b4995cbd0b7f6a1a366ee65f9c4b02ac-Abstract-Conference.html) ‡ | ICLR | 2025-10 | [GitHub](https://github.com/nupurkmr9/npedit) |
| [**Pico-Banana-400K: A Large-Scale Dataset for Text-Guided Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Qian_Pico-Banana-400K_A_Large-Scale_Dataset_for_Text-Guided_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2025-10 | [GitHub](https://github.com/apple-aiml-research/pico-banana-400k)<br>![Stars](https://img.shields.io/github/stars/apple-aiml-research/pico-banana-400k.svg?style=social&label=Star) |
| [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) † | ICLR | 2025-09 | [GitHub](https://github.com/TIGER-AI-Lab/EditReward) |
| [**WeatherCycle: Unpaired Multi-Weather Restoration via Color Space Decoupled Cycle Learning**](https://arxiv.org/abs/2509.23150) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3651329) | 2025-09 | — |
| [**Enhancing Image Deraining Through VLM-Based Data Refinement and Classification**](https://openalex.org/works/W4413278383) | [ICIP](https://doi.org/10.1109/icip55913.2025.11084283) | 2025-08* | — |
| [**TextMEF: Text-guided Prompt Learning for Multi-exposure Image Fusion**](https://www.ijcai.org/proceedings/2025/175) | IJCAI | 2025-08 | — |
| [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/wangsen99/GEFU) |
| [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://arxiv.org/abs/2507.06140) | [TRPMS](https://doi.org/10.1109/trpms.2025.3638141) | 2025-07 | [GitHub](https://github.com/hao1635/LangMamba) |
| [**Transformer-based infrared and visible image fusion with language-driven loss**](https://openalex.org/works/W4407744346) | [IJAHUC](https://doi.org/10.1504/ijahuc.2025.147567) | 2025-07 | — |
| [**When Schrödinger Bridge Meets Real-World Image Dehazing with Unpaired Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Lan_When_Schrodinger_Bridge_Meets_Real-World_Image_Dehazing_with_Unpaired_Training_ICCV_2025_paper.html) | ICCV | 2025-07 | [GitHub](https://github.com/ywxjm/DehazeSB) |
| [**One-Step Diffusion-based Real-World Image Super-Resolution with Visual Perception Distillation**](https://arxiv.org/abs/2506.02605) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2026.133066) | 2025-06 | — |
| [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) | CVPR | 2025-06 | [GitHub](https://github.com/alexlai2860/SnowMaster) |
| [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) | ICLR | 2025-06 | [GitHub](https://github.com/cvlab-kaist/TAIR) |
| [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://arxiv.org/abs/2506.18564) † | [AAAI](https://doi.org/10.1609/aaai.v40i15.38285) | 2025-06 | [GitHub](https://github.com/xuanyuzhang21/VQ-Insight) |
| [**CLIP-aware Domain-Adaptive Super-Resolution**](https://arxiv.org/abs/2505.12391) · CDASR | [Multimedia Systems](https://link.springer.com/article/10.1007/s00530-025-01849-8) | 2025-05 | — |
| [**UDAN-CLIP: Diffusion attention network with contrastive language-image joint learning for underwater image enhancement**](https://arxiv.org/abs/2505.19895) | [PR](https://doi.org/10.1016/j.patcog.2026.113573) | 2025-05 | [GitHub](https://github.com/BRAIN-Lab-AI/UDAN-CLIP) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) | CVPR | 2025-04 | — |
| [**Controlling vision-language model for enhancing image restoration**](https://openalex.org/works/W4409252419) | [IVC](https://doi.org/10.1016/j.imavis.2025.105538) | 2025-04* | — |
| [**DeepSPG: Exploring Deep Semantic Prior Guidance for Low-light Image Enhancement with Multimodal Learning**](https://arxiv.org/abs/2504.19127) | [ICMR](https://doi.org/10.1145/3731715.3733302) | 2025-04 | — |
| [**DreamFuse: Adaptive Image Fusion with Diffusion Transformer**](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_DreamFuse_Adaptive_Image_Fusion_with_Diffusion_Transformer_ICCV_2025_paper.html) | ICCV | 2025-04 | [GitHub](https://github.com/LL3RD/DreamFuse-Code) |
| [**CLIP-RestoreX: Restore Image Structure and Perception in Exposure Correction**](https://openalex.org/works/W4409368387) | [AAAI](https://doi.org/10.1609/aaai.v39i4.32392) | 2025-03 | [Project](https://github.com/HXDreamChaser/CLIP-RestoreX) |
| [**Instruct-CLIP: Improving Instruction-Guided Image Editing with Automated Data Refinement Using Contrastive Learning**](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Instruct-CLIP_Improving_Instruction-Guided_Image_Editing_with_Automated_Data_Refinement_Using_CVPR_2025_paper.html) ‡ | CVPR | 2025-03 | [GitHub](https://github.com/SherryXTChen/Instruct-CLIP) |
| [**CLIP-Optimized Multimodal Image Enhancement via ISP-CNN Fusion for Coal Mine IoVT Under Uneven Illumination**](https://arxiv.org/abs/2502.19450) | [IoT-J](https://doi.org/10.1109/jiot.2025.3590733) | 2025-02 | — |
| [**Unveiling the Underwater World: CLIP Perception Model-Guided Underwater Image Enhancement**](https://arxiv.org/abs/2507.06234) | [PR](https://doi.org/10.1016/j.patcog.2025.111395) | 2025-01* | [GitHub](https://github.com/Ave001025/UIE_CLIP) |
| [**Leveraging Content and Context Cues for Low-Light Image Enhancement**](https://arxiv.org/abs/2412.07693) | [TMM](https://doi.org/10.1109/tmm.2025.3543047) | 2024-12 | [GitHub](https://github.com/igor-morawski/tmm-sem) |
| [**RAP-SR: RestorAtion Prior Enhancement in Diffusion Models for Realistic Image Super-Resolution**](https://arxiv.org/abs/2412.07149) | [AAAI](https://doi.org/10.1609/aaai.v39i7.32832) | 2024-12 | [GitHub](https://github.com/W-JG/RAP-SR) |
| [**Unified Image Restoration and Enhancement: Degradation Calibrated Cycle Reconstruction Diffusion Model**](https://arxiv.org/abs/2412.14630) | [PR](https://doi.org/10.1016/j.patcog.2025.112073) | 2024-12 | [GitHub](https://github.com/hejh8/CycleRDM)<br>![Stars](https://img.shields.io/github/stars/hejh8/CycleRDM.svg?style=social&label=Star) |
| [**AnyEdit: Mastering Unified High-Quality Image Editing for Any Idea**](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_AnyEdit_Mastering_Unified_High-Quality_Image_Editing_for_Any_Idea_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/ZJU4EmbodiedAI/AnyEdit) |
| [**DreamClear: High-Capacity Real-World Image Restoration with Privacy-Safe Dataset Curation**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6452474601429509f3035dc81c233226-Abstract-Conference.html) *secondary* | NeurIPS | 2024-10 | [GitHub](https://github.com/shallowdream204/DreamClear) |
| [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://arxiv.org/abs/2410.16095) | [MMAsia](https://doi.org/10.1145/3696409.3700178) | 2024-10 | [GitHub](https://github.com/wangzrk/LMHaze) |
| [**Contourlet Residual for Prompt Learning Enhanced Infrared Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/391_ECCV_2024_paper.php) | ECCV | 2024-09 | [GitHub](https://github.com/hey-it-s-me/CoRPLE) |
| [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) · WResVLM | ECCV | 2024-09 | [GitHub](https://github.com/jiaqixuac/WResVLM) |
| [**Perceive-IR: Learning to Perceive Degradation Better for All-in-One Image Restoration**](https://arxiv.org/abs/2408.15994) | [TIP](https://doi.org/10.1109/tip.2025.3566300) | 2024-08 | [GitHub](https://github.com/House-yuyu/Perceive-IR) |
| [**Prompt-Guided Image-Adaptive Neural Implicit Lookup Tables for Interpretable Image Enhancement**](https://arxiv.org/abs/2408.11055) | [ACM MM](https://doi.org/10.1145/3664647.3680743) | 2024-08 | [GitHub](https://github.com/satoshi-kosugi/PG-IA-NILUT)<br>![Stars](https://img.shields.io/github/stars/satoshi-kosugi/PG-IA-NILUT.svg?style=social&label=Star) |
| [**Triplane-Smoothed Video Dehazing with CLIP-Enhanced Generalization**](https://openalex.org/works/W4401215246) | [IJCV](https://link.springer.com/article/10.1007/s11263-024-02161-0) | 2024-08 | — |
| [**Cycle Contrastive Adversarial Learning for Unsupervised image Deraining**](https://arxiv.org/abs/2407.11750) · CCLGAN | arXiv | 2024-07 | [GitHub](https://github.com/ChenzhaoNju/CCLGAN)<br>![Stars](https://img.shields.io/github/stars/ChenzhaoNju/CCLGAN.svg?style=social&label=Star) |
| [**HazeCLIP: Towards Language Guided Real-World Image Dehazing**](https://arxiv.org/abs/2407.13719) | [ICASSP](https://doi.org/10.1109/icassp49660.2025.10889509) | 2024-07 | [GitHub](https://github.com/Troivyn/HazeCLIP) |
| [**Cycle contrastive adversarial learning with structural consistency for unsupervised high-quality image deraining transformer**](https://openalex.org/works/W4399359054) · CCLformer | [Neural Networks](https://doi.org/10.1016/j.neunet.2024.106428) | 2024-06 | [GitHub](https://github.com/ChenzhaoNju/CCLGAN)<br>![Stars](https://img.shields.io/github/stars/ChenzhaoNju/CCLGAN.svg?style=social&label=Star) |
| [**Unsupervised Image Prior via Prompt Learning and CLIP Semantic Guidance for Low-Light Image Enhancement**](https://arxiv.org/abs/2405.11478) | [CVPRW](https://doi.org/10.1109/cvprw63382.2024.00604) | 2024-05 | [Project](https://github.com/igor-morawski/NTIRE24) |
| [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) ‡ | CVPR | 2024-04 | [Data](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**RAVE: Residual vector embedding for CLIP-guided backlit image enhancement**](https://arxiv.org/abs/2404.01889) | [ECCV](https://doi.org/10.1007/978-3-031-72986-7_24) | 2024-04 | [GitHub](https://github.com/Atmyre/RAVE)<br>![Stars](https://img.shields.io/github/stars/Atmyre/RAVE.svg?style=social&label=Star) |
| [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://arxiv.org/abs/2403.06128) | [BIBM](https://doi.org/10.1109/bibm62325.2024.10822519) | 2024-03 | [GitHub](https://github.com/hao1635/LEDA) |
| [**Infrared and Visible Image Fusion with Language-Driven Loss in CLIP Embedding Space**](https://arxiv.org/abs/2402.16267) | [ACM MM](https://doi.org/10.1145/3746027.3755182) | 2024-02 | [GitHub](https://github.com/wyhlaowang/LDFusion)<br>![Stars](https://img.shields.io/github/stars/wyhlaowang/LDFusion.svg?style=social&label=Star) |
| [**Low-light Image Enhancement via CLIP-Fourier Guided Wavelet Diffusion**](https://arxiv.org/abs/2401.03788) · CFWD | [TOMM](https://doi.org/10.1145/3764933) | 2024-01 | [GitHub](https://github.com/hejh8/CFWD) |
| [**CLIP Guided Image-perceptive Prompt Learning for Image Enhancement**](https://arxiv.org/abs/2311.03943) | arXiv | 2023-11 | — |
| [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) | arXiv | 2023-11 | [GitHub](https://github.com/allenai/satlas-super-resolution)<br>![Stars](https://img.shields.io/github/stars/allenai/satlas-super-resolution.svg?style=social&label=Star) |
| [**Implicit neural representation for cooperative low-light image enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Yang_Implicit_Neural_Representation_for_Cooperative_Low-light_Image_Enhancement_ICCV_2023_paper.html) | ICCV | 2023-03 | [GitHub](https://github.com/Ysz2022/NeRCo)<br>![Stars](https://img.shields.io/github/stars/Ysz2022/NeRCo.svg?style=social&label=Star) |
| [**Iterative Prompt Learning for Unsupervised Backlit Image Enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Liang_Iterative_Prompt_Learning_for_Unsupervised_Backlit_Image_Enhancement_ICCV_2023_paper.html) · CLIP-LIT | ICCV | 2023-03 | [GitHub](https://github.com/ZhexinLiang/CLIP-LIT) |

[↑ Browse](#top)

<a id="rewards"></a>

#### 2.3.3 Rewards in training · 31

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) | arXiv | 2026-12 | — |
| [**PrismRestore: A Compact Restoration Toolbox for Agentic Image Restoration**](https://arxiv.org/abs/2611.24915) | arXiv | 2026-11 | — |
| [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) ‡ | arXiv | 2026-10 | [GitHub](https://github.com/vivo/BluePixel) |
| [**EvoASF: Text guided evolutionary adaptive fusion for human preference aligned infrared visible image fusion**](https://openalex.org/works/W7214338450) | [Knowledge-Based Systems](https://doi.org/10.1016/j.knosys.2026.117087) | 2026-09* | — |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) | arXiv | 2026-09 | — |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) ‡ *restorer* | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) † | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) *restorer* | ICML | 2026-06 | [GitHub](https://github.com/PolyX-Research/Robust-U1) |
| [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) † | NeurIPS | 2026-06 | [GitHub](https://github.com/nianbai006/SDG) |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) ‡ | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| [**Fusion in Your Way: Aligning Image Fusion with Heterogeneous Demands via Direct Preference Optimization**](https://openaccess.thecvf.com/content/CVPR2026/html/Su_Fusion_in_Your_Way_Aligning_Image_Fusion_with_Heterogeneous_Demands_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/suweijian1996/DPOFusion) |
| [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) | NeurIPS | 2026-05 | [GitHub](https://github.com/xsyshuishui/Opera) |
| [**Stable-Layers: Fine-Tuning Image Layer Decomposition Models with VLM-Scored Reinforcement Learning**](https://arxiv.org/abs/2605.30257) ‡ | arXiv | 2026-05 | [GitHub](https://github.com/Stability-AI/Stable-Layers) |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) ‡ | CVPR | 2026-04 | — |
| [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) † | ECCV | 2026-03 | [GitHub](https://github.com/IntMeGroup/EditHF) |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) ‡ | ICML | 2026-02 | [GitHub](https://github.com/langmanbusi/CoCoEdit) |
| [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) ‡ | ECCV | 2025-12 | [GitHub](https://github.com/JIA-Lab-research/RePlan) |
| [**Restore-R1: Efficient Image Restoration Agents via Reinforcement Learning with Multimodal LLM Perceptual Feedback**](https://openaccess.thecvf.com/content/CVPR2026F/html/Lu_Restore-R1_Efficient_Image_Restoration_Agents_via_Reinforcement_Learning_with_Multimodal_CVPRF_2026_paper.html) | CVPR Findings | 2025-12 | — |
| [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) ‡ | arXiv | 2025-12 | [GitHub](https://github.com/Liuxinyv/ReViSE) |
| [**Enhancing Diffusion-based Restoration Models via Difficulty-Adaptive Reinforcement Learning with IQA Reward**](https://arxiv.org/abs/2511.01645) | arXiv | 2025-11 | — |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) ‡ | arXiv | 2025-11 | — |
| [**UniGen-1.5: Enhancing Image Generation and Editing through Reward Unification in RL**](https://openaccess.thecvf.com/content/CVPR2026/html/Tian_UniGen-1.5_Enhancing_Image_Generation_and_Editing_through_Reward_Unification_in_CVPR_2026_paper.html) ‡ | CVPR | 2025-11 | [GitHub](https://github.com/apple-aiml-research/ml-unigen) |
| [**Enhancing Blind Face Restoration through Online Reinforcement Learning**](https://arxiv.org/abs/2509.23339) | arXiv | 2025-09 | — |
| [**Hallucination Score: Towards Mitigating Hallucinations in Generative Image Super-Resolution**](https://arxiv.org/abs/2507.14367) | arXiv | 2025-07 | — |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) *restorer* | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1) |
| [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) | NeurIPS | 2025-05 | [GitHub](https://github.com/bryanswkim/Chain-of-Zoom) |
| [**CURVE: CLIP-Utilized Reinforcement Learning for Visual Image Enhancement via Simple Image Processing**](https://arxiv.org/abs/2505.23102) | [ICIP](https://doi.org/10.1109/ICIP55913.2025.11084545) | 2025-05 | — |
| [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) *secondary* | CVPR | 2025-04 | [GitHub](https://github.com/LYL1015/JarvisIR) |
| [**Prompt-Guided Region-Adaptive Enhancement for Aesthetic Low-Light Imaging**](https://arxiv.org/abs/2503.08276) · PromptLNet | [PRCV](https://doi.org/10.1007/978-981-95-5702-8_37) | 2025-03 | — |
| [**StylerDALLE: Language-Guided Style Transfer Using a Vector-Quantized Tokenizer of a Large-Scale Generative Model**](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_StylerDALLE_Language-Guided_Style_Transfer_Using_a_Vector-Quantized_Tokenizer_of_a_ICCV_2023_paper.html) ‡ | ICCV | 2023-03 | [GitHub](https://github.com/zipengxuc/StylerDALLE) |

[↑ Browse](#top)

<a id="feedback"></a>

#### 2.3.4 Selection and feedback at inference · 48

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration**](https://neurips.cc/virtual/2026/poster/155031) | NeurIPS | 2026-12 | [GitHub](https://github.com/SamsungLabs/HalluciText) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) | arXiv | 2026-11 | — |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) | arXiv | 2026-11 | — |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) | arXiv | 2026-11 | — |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) | arXiv | 2026-11 | — |
| [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/measure-before-you-repair)<br>![Stars](https://img.shields.io/github/stars/itu-biai/measure-before-you-repair.svg?style=social&label=Star) |
| [**ProtoFusion: Protocol-Guided Prompt Refinement for Generative Infrared and Visible Image Fusion**](https://arxiv.org/abs/2611.02877) | arXiv | 2026-11 | [Project](https://erfect2020.github.io/ProtoFusion/) |
| [**SIR-Agent: Skill-Augmented Image Restoration Agent with Recursive Self-Improvement**](https://arxiv.org/abs/2611.27285) | arXiv | 2026-11 | — |
| [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) ‡ | arXiv | 2026-10 | [GitHub](https://github.com/vivo/BluePixel) |
| [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) | arXiv | 2026-10 | [GitHub](https://github.com/PolyU-VCLab/HarnessIR) |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) | arXiv | 2026-09 | — |
| [**DARD: Zero-Shot Degradation-Aware Retinex-Guided Diffusion for Low-Light Image Enhancement**](https://arxiv.org/abs/2608.29243) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3735712) | 2026-08 | — |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) | arXiv | 2026-08 | — |
| [**Domain-Grounded Candidate Selection for Agentic Image Editing: A Shadow Removal Case**](https://arxiv.org/abs/2608.06075) | arXiv | 2026-08 | — |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) | arXiv | 2026-07 | — |
| [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) ‡ | arXiv | 2026-07 | [GitHub](https://github.com/drdecurto/LLMforge)<br>![Stars](https://img.shields.io/github/stars/drdecurto/LLMforge.svg?style=social&label=Star) |
| [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) ‡ | ASME IDETC/CIE | 2026-07 | [GitHub](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) | arXiv | 2026-06 | — |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) | ECCV | 2026-06 | — |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) ‡ | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner) |
| [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/NothingIknow/VLM-CC) |
| [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) ‡ | arXiv | 2026-04 | [GitHub](https://github.com/KlingAIResearch/ATR) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) † | AAAI 2027 (accepted) | 2026-04 | [Project](https://github.com/LXDxmu/Q-DeepSight) |
| [**Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)**](https://arxiv.org/abs/2603.16967) ‡ | AAAI 2027 (accepted) | 2026-03 | — |
| [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/saic-fi/RAR) |
| [**FreeInpaint: Tuning-free Prompt Alignment and Visual Rationality Enhancement in Image Inpainting**](https://arxiv.org/abs/2512.21104) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i6.42420) | 2025-12 | [GitHub](https://github.com/CharlesGong12/FreeInpaint) |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) ‡ | arXiv | 2025-11 | — |
| [**Test-Time Preference Optimization for Image Restoration**](https://arxiv.org/abs/2511.19169) | [AAAI](https://doi.org/10.1609/aaai.v40i8.37520) | 2025-11 | [Project](https://github.com/lbc12345/TTPO) |
| [**Dynamic VLM-Guided Negative Prompting for Diffusion Models**](https://ailab.kaist.ac.kr/papers/pdfs/NeurIPSWS2025.pdf) ‡ | NeurIPSW | 2025-10 | [GitHub](https://github.com/KAIST-AILab/VL-DNP) |
| [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) ‡ | arXiv | 2025-10 | [GitHub](https://github.com/HerzogFL/VisPainter)<br>![Stars](https://img.shields.io/github/stars/HerzogFL/VisPainter.svg?style=social&label=Star) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://arxiv.org/abs/2510.08508) | [JSTSP](https://doi.org/10.1109/jstsp.2025.3627128) | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://arxiv.org/abs/2510.08157) ‡ *restorer* | [ECCV](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) ‡ | arXiv | 2025-08 | — |
| [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) *secondary* | NeurIPS | 2025-07 | [GitHub](https://github.com/taco-group/4KAgent) |
| [**Leveraging Vision-Language Models to Select Trustworthy Super-Resolution Samples Generated by Diffusion Models**](https://arxiv.org/abs/2506.20832) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3585092) | 2025-06 | — |
| [**Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_Intelligent_Photo_Retouching_with_Language_Model-Based_Artist_Agents_CVPRF_2026_paper.html) · PhotoArtAgent | CVPR Findings | 2025-05 | — |
| [**LEGO: LLM-enhanced genetic optimization for underwater robot image restoration**](https://openalex.org/works/W4410320260) | [PR](https://doi.org/10.1016/j.patcog.2025.111782) | 2025-05* | [GitHub](https://github.com/yuanzhengthu/LLM4UnderwaterRobot)<br>![Stars](https://img.shields.io/github/stars/yuanzhengthu/LLM4UnderwaterRobot.svg?style=social&label=Star) |
| [**Enabling Instructional Image Editing with In-Context Generation in Large Scale Diffusion Transformer**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb7b55efe349d67ff3ac244aa1ae49d7-Abstract-Conference.html) ‡ | NeurIPS | 2025-04 | [GitHub](https://github.com/River-Zhang/ICEdit) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) *secondary* | arXiv | 2025-04 | — |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) *secondary* | CVPR | 2025-03 | — |
| [**Multi-Agent Image Restoration**](https://arxiv.org/abs/2503.09403) · MAIR *secondary* | [IJCV](https://doi.org/10.1007/s11263-026-02792-5) | 2025-03 | — |
| [**Chat2SVG: Vector Graphics Generation with Large Language Models and Image Diffusion Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Chat2SVG_Vector_Graphics_Generation_with_Large_Language_Models_and_Image_CVPR_2025_paper.html) ‡ *restorer* | CVPR | 2024-11 | [GitHub](https://github.com/kingnobro/Chat2SVG)<br>![Stars](https://img.shields.io/github/stars/kingnobro/Chat2SVG.svg?style=social&label=Star) |
| [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://arxiv.org/abs/2411.09449) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i6.32651) | 2024-11 | [GitHub](https://github.com/speedster01mct/Image-Regeneration) |
| [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) · AgenticIR *secondary* | ICLR | 2024-10 | [GitHub](https://github.com/Kaiwen-Zhu/AgenticIR) |
| [**EditScribe: Non-Visual Image Editing with Natural Language Verification Loops**](https://arxiv.org/abs/2408.06632) ‡ | [ASSETS](https://doi.org/10.1145/3663548.3675599) | 2024-08 | — |
| [**Underwater image enhancement by diffusion model with customized CLIP-classifier**](https://arxiv.org/abs/2405.16214) | [PR](https://doi.org/10.1016/j.patcog.2025.112232) | 2024-05 | [GitHub](https://github.com/OUCVisionGroup/CLIP-UIE) |
| [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://arxiv.org/abs/2404.18598) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i7.32797) | 2024-04 | [GitHub](https://github.com/Sealical/anywhere-multi-agent) |

[↑ Browse](#top)

<a id="controller"></a>

### 2.4 Intelligent Controller

What should happen next? A planner chooses tools, orders operations or revises the plan in response to feedback.

[Tuned planners](#tuned) · [Untuned planners](#untuned) · [Interactive refinement](#interactive)

<a id="tuned"></a>

#### 2.4.1 Tuned planners · 28

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**SpyCraft: Learning Image Retouching Agents through Asymmetric-Information Self-Play**](https://arxiv.org/abs/2612.11545) | arXiv | 2026-12 | — |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) | arXiv | 2026-11 | — |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) | arXiv | 2026-11 | — |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) ‡ | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**AdaRetouch: An Interleaved Vision-Language Agent for Adaptive Multi-Turn Image Retouching**](https://aclanthology.org/2026.emnlp-main.1565/) | EMNLP | 2026-10 | — |
| [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) | arXiv | 2026-10 | [GitHub](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) | arXiv | 2026-09 | — |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://arxiv.org/abs/2609.24768) | [ACM MM](https://doi.org/10.1145/3767308.3835726) | 2026-09 | — |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://arxiv.org/abs/2608.24020) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3836503) | 2026-08 | — |
| [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) | CVPR Findings | 2026-06 | [GitHub](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) ‡ | EMNLP | 2026-06 | — |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) | arXiv | 2026-05 | [Project](https://github.com/CMLab-Korea/DiTTo-arxiv) |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) ‡ | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner) |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) ‡ | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| [**OPERA: An Agent for Image Restoration with End-to-End Planning–Execution Optimization**](https://neurips.cc/virtual/2026/poster/149311) | NeurIPS | 2026-05 | [GitHub](https://github.com/xsyshuishui/Opera) |
| [**VeraRetouch: A Lightweight Fully Differentiable Framework for Multi-Task Reasoning Photo Retouching**](https://arxiv.org/abs/2604.27375) | [SIGGRAPH](https://doi.org/10.1145/3799902.3811065) | 2026-04 | [GitHub](https://github.com/OpenVeraTeam/VeraRetouch) |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) | arXiv | 2026-03 | [Project](https://github.com/WYJGR/PaAgent) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) | ECCV | 2026-03 | — |
| [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) ‡ | ECCV | 2025-12 | [GitHub](https://github.com/JIA-Lab-research/RePlan) |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) ‡ | arXiv | 2025-11 | — |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://openalex.org/works/W4412563195) | [J. Imaging Inform. Med.](https://doi.org/10.1007/s10278-025-01617-0) | 2025-07 | — |
| [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) | NeurIPS | 2025-06 | [GitHub](https://github.com/LYL1015/JarvisArt) |
| [**MonetGPT: Solving Puzzles Enhances MLLMs' Image Retouching Skills**](https://arxiv.org/abs/2505.06176) | [TOG](https://doi.org/10.1145/3730926) | 2025-05 | [GitHub](https://github.com/niladridutt/monetGPT) |
| [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) | CVPR | 2025-04 | [GitHub](https://github.com/LYL1015/JarvisIR) |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) | CVPR | 2025-03 | — |
| [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) ‡ | NeurIPS | 2024-10 | [GitHub](https://github.com/SkyworkAI/Vitron) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) | NeurIPS | 2024-07 | — |
| [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) *secondary* | ECCV | 2023-10 | [GitHub](https://github.com/jiangyitong/AutoDIR) |

[↑ Browse](#top)

<a id="untuned"></a>

#### 2.4.2 Untuned planners · 46

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering**](https://arxiv.org/abs/2612.14084) | arXiv | 2026-12 | [Project](https://xupaya.github.io/dragent/) |
| [**Mathes: Multi-Agent Tool Harness Framework with Evolving Strategies for Agentic Single-view 3D Reconstruction**](https://arxiv.org/abs/2612.10899) | arXiv | 2026-12 | [GitHub](https://github.com/adamcwan/mathes)<br>![Stars](https://img.shields.io/github/stars/adamcwan/mathes.svg?style=social&label=Star) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| [**VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification**](https://arxiv.org/abs/2612.02631) ‡ | arXiv | 2026-12 | — |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) | arXiv | 2026-11 | — |
| [**Beyond Appearance: Evidence-Guided Programmatic 3D Scene Reconstruction with Agentic Lighting Reasoning**](https://arxiv.org/abs/2611.24565) | arXiv | 2026-11 | [GitHub](https://github.com/lyf1212/LightHarness_Code)<br>![Stars](https://img.shields.io/github/stars/lyf1212/LightHarness_Code.svg?style=social&label=Star) |
| [**CoAgent3D: Relation-Guided Cooperative Repair for Agentic 3D Scene Reconstruction**](https://arxiv.org/abs/2611.41251) | arXiv | 2026-11 | [GitHub](https://github.com/NJU3DV-HumanoidGroup/CoAgent3D)<br>![Stars](https://img.shields.io/github/stars/NJU3DV-HumanoidGroup/CoAgent3D.svg?style=social&label=Star) |
| [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/measure-before-you-repair) |
| [**SIR-Agent: Skill-Augmented Image Restoration Agent with Recursive Self-Improvement**](https://arxiv.org/abs/2611.27285) | arXiv | 2026-11 | — |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) ‡ | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) ‡ | arXiv | 2026-10 | [GitHub](https://github.com/vivo/BluePixel) |
| [**CADFather: Autonomous CAD Reconstruction through Coordinated Tool Use**](https://arxiv.org/abs/2610.09127) ‡ | arXiv | 2026-10 | [GitHub](https://github.com/kulibinai/cadfather)<br>![Stars](https://img.shields.io/github/stars/kulibinai/cadfather.svg?style=social&label=Star) |
| [**From Static Models to Editable CAD: A Design-Intent-Aware Framework for Reverse Parametrization**](https://arxiv.org/abs/2611.00777) ‡ | arXiv | 2026-10 | — |
| [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) | arXiv | 2026-10 | [GitHub](https://github.com/PolyU-VCLab/HarnessIR) |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) ‡ | arXiv | 2026-09 | — |
| [**After a Decade: Bringing Shadow Removal into the Real World with Agentic Training Data**](https://arxiv.org/abs/2609.38607) | arXiv | 2026-09 | — |
| [**Agentic Multimodal Models for Environmental Hyperspectral Unmixing**](https://arxiv.org/abs/2609.01289) ‡ | arXiv | 2026-09 | — |
| [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://arxiv.org/abs/2609.01148) | [ECCV](https://doi.org/10.1007/978-3-032-37490-5_32) | 2026-09 | [GitHub](https://github.com/DragonisCV/EyeControl) |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) | arXiv | 2026-09 | — |
| [**AgenticCADedit: A Stateful, Tool-Mediated Agentic Approach to Multimodal 3D CAD Editing**](https://arxiv.org/abs/2609.29621) ‡ | arXiv | 2026-08 | [GitHub](https://github.com/agenticCADedit/agenticCADedit)<br>![Stars](https://img.shields.io/github/stars/agenticCADedit/agenticCADedit.svg?style=social&label=Star) |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) | arXiv | 2026-08 | — |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) | arXiv | 2026-08 | — |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) | arXiv | 2026-07 | — |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) | arXiv | 2026-06 | — |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) | ECCV | 2026-06 | — |
| [**Voice-controlled super-resolution ultrasound imaging and reporting powered by multimodal large language models**](https://doi.org/10.1038/s41746-026-02924-8) | npj Digital Medicine | 2026-06 | — |
| [**EvoIR-Agent: Self-Evolving Image Restoration Agentic System via Experience-Driven Learning**](https://arxiv.org/abs/2605.22208) | arXiv | 2026-05 | [Project](https://github.com/rightleft-123/EvoIRAgent) |
| [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) ‡ | arXiv | 2026-04 | [GitHub](https://github.com/KlingAIResearch/ATR) |
| [**Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)**](https://arxiv.org/abs/2603.16967) ‡ | AAAI 2027 (accepted) | 2026-03 | — |
| [**PerTouch: VLM-Driven Agent for Personalized and Semantic Image Retouching**](https://arxiv.org/abs/2511.12998) | [AAAI](https://doi.org/10.1609/aaai.v40i4.37264) | 2025-11 | [GitHub](https://github.com/Auroral703/PerTouch) |
| [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) ‡ | arXiv | 2025-10 | [GitHub](https://github.com/HerzogFL/VisPainter) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://arxiv.org/abs/2510.08508) | [JSTSP](https://doi.org/10.1109/jstsp.2025.3627128) | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) ‡ | CVPRW | 2025-09 | [Project](https://instructvton.github.io/instruct-vton.github.io/) |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) ‡ | arXiv | 2025-08 | — |
| [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) | NeurIPS | 2025-07 | [GitHub](https://github.com/taco-group/4KAgent) |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://openalex.org/works/W4412563195) | [J. Imaging Inform. Med.](https://doi.org/10.1007/s10278-025-01617-0) | 2025-07 | — |
| [**SurgVisAgent: Multimodal Agentic Model for Versatile Surgical Visual Enhancement**](https://arxiv.org/abs/2507.02252) | arXiv | 2025-07 | — |
| [**Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_Intelligent_Photo_Retouching_with_Language_Model-Based_Artist_Agents_CVPRF_2026_paper.html) · PhotoArtAgent | CVPR Findings | 2025-05 | — |
| [**Light as Deception: GPT-driven Natural Relighting Against Vision-Language Pre-training Models**](https://arxiv.org/abs/2505.24227) ‡ | arXiv | 2025-05 | — |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) | arXiv | 2025-03 | — |
| [**ChatCAD: An MLLM-Guided Framework for Zero-shot CAD Drawing Restoration**](https://openalex.org/works/W4408355277) | [ICASSP](https://doi.org/10.1109/icassp49660.2025.10890248) | 2025-03 | — |
| [**Multi-Agent Image Restoration**](https://arxiv.org/abs/2503.09403) · MAIR | [IJCV](https://doi.org/10.1007/s11263-026-02792-5) | 2025-03 | — |
| [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) · AgenticIR | ICLR | 2024-10 | [GitHub](https://github.com/Kaiwen-Zhu/AgenticIR) |
| [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) ‡ | arXiv · CVPRW report | 2024-07 | [GitHub](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://arxiv.org/abs/2404.18598) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i7.32797) | 2024-04 | [GitHub](https://github.com/Sealical/anywhere-multi-agent) |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) | arXiv | 2023-11 | — |

[↑ Browse](#top)

<a id="interactive"></a>

#### 2.4.3 Interactive refinement · 9

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_IEA_Amateur-Friendly_Conversational_Image_Editing_Agent_via_Three_Stages_of_CVPRF_2026_paper.html) | CVPR Findings | 2026-06 | [GitHub](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**PerTouch: VLM-Driven Agent for Personalized and Semantic Image Retouching**](https://arxiv.org/abs/2511.12998) | [AAAI](https://doi.org/10.1609/aaai.v40i4.37264) | 2025-11 | [GitHub](https://github.com/Auroral703/PerTouch) |
| [**Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_Intelligent_Photo_Retouching_with_Language_Model-Based_Artist_Agents_CVPRF_2026_paper.html) · PhotoArtAgent | CVPR Findings | 2025-05 | — |
| [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/robbyant-research/MagicQuill) |
| [**EditScribe: Non-Visual Image Editing with Natural Language Verification Loops**](https://arxiv.org/abs/2408.06632) ‡ | [ASSETS](https://doi.org/10.1145/3663548.3675599) | 2024-08 | — |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) | arXiv | 2024-01 | — |
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) | arXiv | 2023-11 | — |
| [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](https://arxiv.org/abs/2311.00571) ‡ | arXiv | 2023-11 | [GitHub](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo) |
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) ‡ | EMNLP | 2023-03 | — |

[↑ Browse](#top)

<a id="restorer"></a>

## 3 VLM as Restorer

The language or multimodal backbone predicts the representation from which the output is decoded or rendered. Some of these models also describe content or estimate degradation.

[Discrete tokens](#tokens) · [Continuous features](#features) · [Vector paths](#paths) · [Supporting techniques](#support)

<a id="tokens"></a>

### 3.1 Discrete tokens

<a id="discrete-sequential"></a>

#### 3.1.1 Sequential prediction · 8

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) ‡ | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**Unified Multimodal Autoregressive Modeling with Shared Context—Visual Tokenizer is Key to Unification**](https://icml.cc/virtual/2026/poster/62086) ‡ | ICML | 2026-06 | [GitHub](https://github.com/ShareLab-SII/UniAR) |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) ‡ | NeurIPS | 2025-06 | — |
| [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) | arXiv | 2025-06 | [GitHub](https://github.com/Junboooo/RealSR-R1) |
| [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) · PURE | ICCV | 2025-03 | [GitHub](https://github.com/nonwhy/PURE) |
| [**HealthGPT: A Medical Large Vision-Language Model for Unifying Comprehension and Generation via Heterogeneous Knowledge Adaptation**](https://proceedings.mlr.press/v267/lin25n.html) | ICML | 2025-02 | [GitHub](https://github.com/ZJU4HealthCare/HealthGPT) |
| [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) · V2L-Tokenizer | CVPR | 2024-03 | [GitHub](https://github.com/zh460045050/V2L-Tokenizer) |
| [**NÜWA-LIP: Language-guided Image Inpainting with Defect-free VQGAN**](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_NUWA-LIP_Language-Guided_Image_Inpainting_With_Defect-Free_VQGAN_CVPR_2023_paper.html) | CVPR | 2022-02 | — |

[↑ Browse](#top)

<a id="features"></a>

### 3.2 Continuous features

[Sequential prediction](#continuous-sequential) · [Parallel prediction](#continuous-parallel) · [Iterative prediction](#continuous-iterative)

<a id="continuous-sequential"></a>

#### 3.2.1 Sequential prediction · 1

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) | arXiv | 2024-05 | [GitHub](https://github.com/bytetriper/LM4LV) |

[↑ Browse](#top)

<a id="continuous-parallel"></a>

#### 3.2.2 Parallel prediction · 1

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) | arXiv | 2024-06 | — |

[↑ Browse](#top)

<a id="continuous-iterative"></a>

#### 3.2.3 Iterative prediction · 6

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) | ICML | 2026-06 | [GitHub](https://github.com/PolyX-Research/Robust-U1) |
| [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) ‡ | arXiv | 2026-05 | [GitHub](https://github.com/GeorgeMLP/sketch_edit) |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) | arXiv | 2026-03 | — |
| [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) | CVPR | 2025-12 | [Project](https://github.com/lwq20020127/UARE) |
| [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) ‡ | CVPR | 2025-11 | [GitHub](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://arxiv.org/abs/2510.08157) ‡ | [ECCV](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |

[↑ Browse](#top)

<a id="paths"></a>

### 3.3 Vector paths

<a id="vector-sequential"></a>

#### 3.3.1 Sequential prediction · 2

ReDraw predicts paths for a renderer. Chat2SVG uses the same representation for graphics generation.

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) | arXiv | 2026-11 | — |
| [**Chat2SVG: Vector Graphics Generation with Large Language Models and Image Diffusion Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Chat2SVG_Vector_Graphics_Generation_with_Large_Language_Models_and_Image_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/kingnobro/Chat2SVG) |

[↑ Browse](#top)

<a id="support"></a>

### 3.4 Supporting techniques

<a id="tokenizers"></a>

#### 3.4.1 Tokenizers · 10

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Studying Image Tokenizers as Visual Languages in Unified Multimodal Models**](https://arxiv.org/abs/2609.09143) | arXiv | 2026-09 | — |
| [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) | arXiv | 2026-06 | [Project](https://github.com/wdrink/ARM) |
| [**Rosetta Stone For Unified MLLMs: A Unified Tokenizer to Decipher Understanding and Generation**](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Rosetta_Stone_For_Unified_MLLMs_A_Unified_Tokenizer_to_Decipher_CVPR_2026_paper.html) | CVPR | 2026-06 | — |
| [**Unified Multimodal Autoregressive Modeling with Shared Context—Visual Tokenizer is Key to Unification**](https://icml.cc/virtual/2026/poster/62086) | ICML | 2026-06 | [GitHub](https://github.com/ShareLab-SII/UniAR) |
| [**SemHiTok: A Unified Image Tokenizer via Semantic-Guided Hierarchical Codebook for Multimodal Understanding and Generation**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/49ffa271264808cf500ea528ed8ec9b3-Abstract-Conference.html) | ICLR | 2025-03 | — |
| [**TokenFlow: Unified Image Tokenizer for Multimodal Understanding and Generation**](https://openaccess.thecvf.com/content/CVPR2025/html/Qu_TokenFlow_Unified_Image_Tokenizer_for_Multimodal_Understanding_and_Generation_CVPR_2025_paper.html) | CVPR | 2024-12 | [GitHub](https://github.com/ByteVisionLab/TokenFlow)<br>![Stars](https://img.shields.io/github/stars/ByteVisionLab/TokenFlow.svg?style=social&label=Star) |
| [**VILA-U: a Unified Foundation Model Integrating Visual Understanding and Generation**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e9e140df6de01afb672cb859d203c307-Abstract-Conference.html) | ICLR | 2024-09 | [GitHub](https://github.com/mit-han-lab/vila-u)<br>![Stars](https://img.shields.io/github/stars/mit-han-lab/vila-u.svg?style=social&label=Star) |
| [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) · V2L-Tokenizer | CVPR | 2024-03 | [GitHub](https://github.com/zh460045050/V2L-Tokenizer) |
| [**Language Model Beats Diffusion - Tokenizer is key to visual generation**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/036912a83bdbb1fd792baf6532f102d8-Abstract-Conference.html) | ICLR | 2023-10 | — |
| [**Taming Transformers for High-Resolution Image Synthesis**](https://openaccess.thecvf.com/content/CVPR2021/html/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.html) | CVPR | 2020-12 | [GitHub](https://github.com/CompVis/taming-transformers)<br>![Stars](https://img.shields.io/github/stars/CompVis/taming-transformers.svg?style=social&label=Star) |

[↑ Browse](#top)

<a id="tasks"></a>

## 4 Task and Domain Perspectives

These lists cut across the functional roles. A method may appear in more than one domain.

[Inpainting and completion](#inpainting) · [Image fusion](#fusion) · [Medical imaging](#medical) · [Remote sensing, video and 3D data](#domains)

<a id="inpainting"></a>

### 4.1 Inpainting and completion · 60

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation**](https://arxiv.org/abs/2612.18421) | arXiv | 2026-12 | — |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) | arXiv | 2026-11 | — |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) | arXiv | 2026-08 | — |
| [**Follow-Your-Preference++: Rethinking Preference Alignment for Image Inpainting**](https://arxiv.org/abs/2606.03216) | arXiv | 2026-06 | [GitHub](https://github.com/shenytzzz/Follow-Your-Preference) |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://openalex.org/works/W7164191635) | [AIR](https://link.springer.com/article/10.1007/s10462-026-11602-w) | 2026-06 | — |
| [**SeamEdit: A Black-Box VLM-Agnostic Pipeline for Large-Image Semantic Editing**](https://arxiv.org/abs/2606.13041) ‡ | arXiv | 2026-06 | [Project](https://github.com/lvxiangyu11/SeamEdit) |
| [**Interaction-Consistent Object Removal via MLLM-Based Reasoning**](https://arxiv.org/abs/2602.01298) ‡ | arXiv | 2026-02 | [GitHub](https://github.com/TainanKyle/REORM) |
| [**FreeInpaint: Tuning-free Prompt Alignment and Visual Rationality Enhancement in Image Inpainting**](https://arxiv.org/abs/2512.21104) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i6.42420) | 2025-12 | [GitHub](https://github.com/CharlesGong12/FreeInpaint) |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://arxiv.org/abs/2511.13478) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i6.42464) | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| [**A structural information-guided cross-modal method for damaged inscription inpainting via vision-language models**](https://doi.org/10.1038/s40494-025-02059-1) | npj Heritage Science | 2025-10 | [GitHub](https://github.com/liuyunjing0306/CINet) |
| [**One Stone with Two Birds: A Null-Text-Null Frequency-Aware Diffusion Models for Text-Guided Image Inpainting**](https://neurips.cc/virtual/2025/poster/119863) ‡ | NeurIPS | 2025-10 | [GitHub](https://github.com/htyjers/NTN-Diff) |
| [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) | ICCV | 2025-10 | [GitHub](https://github.com/Roveer/Patch-Based-Adapter) |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) ‡ | CVPRW | 2025-09 | [Project](https://instructvton.github.io/instruct-vton.github.io/) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) ‡ | arXiv | 2025-09 | — |
| [**Token Painter: Training-Free Text-Guided Image Inpainting via Mask Autoregressive Models**](https://arxiv.org/abs/2509.23919) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i7.37456) | 2025-09 | [GitHub](https://github.com/longtaojiang/Token-Painter) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) ‡ | Journal of Multimedia Information System | 2025-09 | — |
| [**CTD-inpainting: Towards the Coherence of Text-driven Inpainting with Blended Diffusion**](https://openalex.org/works/W4409661833) | [Information Fusion](https://doi.org/10.1016/j.inffus.2025.103163) | 2025-04* | — |
| [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) | ICCV | 2025-03 | [GitHub](https://github.com/ZhehuiWu/MP-HSIR) |
| [**BrushEdit: All-In-One Image Inpainting and Editing**](https://arxiv.org/abs/2412.10316) ‡ | [TPAMI](https://doi.org/10.1109/tpami.2026.3695011) | 2024-12 | [GitHub](https://github.com/TencentARC/BrushEdit) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) | arXiv | 2024-12 | — |
| [**FreeCond: Free Lunch in the Input Conditions of Text-Guided Inpainting**](https://openaccess.thecvf.com/content/WACV2026/html/Hsiao_FreeCond_Free_Lunch_in_the_Input_Conditions_of_Text-Guided_Inpainting_WACV_2026_paper.html) ‡ | WACV | 2024-11 | [GitHub](https://github.com/basiclab/FreeCond) |
| [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://arxiv.org/abs/2411.19050) | [WACV](https://doi.org/10.1109/wacv61041.2025.00592) | 2024-11 | [GitHub](https://github.com/cilabuniba/i-dream-my-painting) |
| [**MagicQuill: An intelligent interactive image editing system**](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_MagicQuill_An_Intelligent_Interactive_Image_Editing_System_CVPR_2025_paper.html) ‡ | CVPR | 2024-11 | [GitHub](https://github.com/robbyant-research/MagicQuill) |
| [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) | arXiv | 2024-10 | [GitHub](https://github.com/shallowdream204/LoRA-IR) |
| [**Improving Text-guided Object Inpainting with Semantic Pre-inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6251_ECCV_2024_paper.php) ‡ | ECCV | 2024-09 | [GitHub](https://github.com/Nnn-s/CATdiffusion) |
| [**DAFT-GAN: Dual Affine Transformation Generative Adversarial Network for Text-Guided Image Inpainting**](https://arxiv.org/abs/2408.04962) | [ACM MM](https://doi.org/10.1145/3664647.3681662) | 2024-08 | [GitHub](https://github.com/hwidong-kim/DAFT-GAN) |
| [**CLII: Visual-Text Inpainting via Cross-Modal Predictive Interaction**](https://arxiv.org/abs/2407.16204) | arXiv | 2024-07 | — |
| [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) ‡ | arXiv · CVPRW report | 2024-07 | [GitHub](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| [**Bimodal text-guided image restoration algorithm**](https://openalex.org/works/W4404479483) ‡ | [ICCIR](https://doi.org/10.1145/3687488.3687551) | 2024-06 | — |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) | CVPR | 2024-06 | — |
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) | arXiv | 2024-06 | — |
| [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) | arXiv | 2024-05 | [GitHub](https://github.com/bytetriper/LM4LV) |
| [**PromptFix: You Prompt and We Fix the Photo**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/468c9ec4215e05b6488ac307d377662e-Abstract-Conference.html) | NeurIPS | 2024-05 | [GitHub](https://github.com/yeates/PromptFix) |
| [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://arxiv.org/abs/2404.18598) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i7.32797) | 2024-04 | [GitHub](https://github.com/Sealical/anywhere-multi-agent) |
| [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) ‡ | CVPR | 2024-04 | [Data](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) · V2L-Tokenizer | CVPR | 2024-03 | [GitHub](https://github.com/zh460045050/V2L-Tokenizer) |
| [**BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3014_ECCV_2024_paper.php) ‡ | ECCV | 2024-03 | [GitHub](https://github.com/TencentARC/BrushNet) |
| [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://arxiv.org/abs/2403.12035) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i10.33203) | 2024-03 | [GitHub](https://github.com/zibojia/COCOCO) |
| [**MMGInpainting: Multi-Modality Guided Image Inpainting Based on Diffusion Models**](https://openalex.org/works/W4393253100) | [TMM](https://doi.org/10.1109/tmm.2024.3382484) | 2024-03 | [GitHub](https://github.com/skipper-zc/MMGInpainting) |
| [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) ‡ | CVPR | 2024-01 | [GitHub](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| [**A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7554_ECCV_2024_paper.php) | ECCV | 2023-12 | [GitHub](https://github.com/open-mmlab/PowerPaint) |
| [**DreamInpainter: Text-Guided Subject-Driven Image Inpainting with Diffusion Models**](https://arxiv.org/abs/2312.03771) ‡ | arXiv | 2023-12 | — |
| [**HD-Painter: High-Resolution and Prompt-Faithful Text-Guided Image Inpainting with Diffusion Models**](https://iclr.cc/virtual/2025/poster/30867) ‡ | ICLR | 2023-12 | [GitHub](https://github.com/Picsart-AI-Research/HD-Painter) |
| [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](https://arxiv.org/abs/2312.01771) | [TMLR](https://openreview.net/forum?id=qBTgnk2HAf) | 2023-12 | [GitHub](https://github.com/xvjiarui/IMProv) |
| [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](https://arxiv.org/abs/2311.00571) ‡ | arXiv | 2023-11 | [GitHub](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo) |
| [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) ‡ | ECCV | 2023-11 | [GitHub](https://github.com/JIA-Lab-research/LLMGA) |
| [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) · DA-CLIP | ICLR | 2023-10 | [GitHub](https://github.com/Algolzw/daclip-uir) |
| [**Magicremover: Tuning-free Text-guided Image inpainting with Diffusion Models**](https://arxiv.org/abs/2310.02848) ‡ | arXiv | 2023-10 | [Project](https://github.com/exisas/Magicremover) |
| [**Uni-paint: A Unified Framework for Multimodal Image Inpainting with Pretrained Diffusion Model**](https://arxiv.org/abs/2310.07222) | [ACM MM](https://doi.org/10.1145/3581783.3612200) | 2023-10 | [GitHub](https://github.com/ysy31415/unipaint) |
| [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://arxiv.org/abs/2307.11932) | [ICRA](https://doi.org/10.1109/icra57147.2024.10611694) | 2023-07 | [GitHub](https://github.com/submagr/RIC) |
| [**InNeRF360: Text-Guided 3D-Consistent Object Inpainting on 360-degree Neural Radiance Fields**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InNeRF360_Text-Guided_3D-Consistent_Object_Inpainting_on_360-degree_Neural_Radiance_Fields_CVPR_2024_paper.html) ‡ | CVPR | 2023-05 | [GitHub](https://github.com/IVRL/InNeRF360) |
| [**Inst-Inpaint: Instructing to Remove Objects with Diffusion Models**](https://arxiv.org/abs/2304.03246) ‡ | [IJCV](https://doi.org/10.1007/s11263-026-03110-9) | 2023-04 | [GitHub](https://github.com/abyildirim/inst-inpaint) |
| [**DiffIR: Efficient Diffusion Model for Image Restoration**](https://openaccess.thecvf.com/content/ICCV2023/html/Xia_DiffIR_Efficient_Diffusion_Model_for_Image_Restoration_ICCV_2023_paper.html) *baseline* | ICCV | 2023-03 | [GitHub](https://github.com/Zj-BinXia/DiffIR)<br>![Stars](https://img.shields.io/github/stars/Zj-BinXia/DiffIR.svg?style=social&label=Star) |
| [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://arxiv.org/abs/2302.14736) | [TVCG](https://doi.org/10.1109/TVCG.2025.3550844) | 2023-02 | [GitHub](https://github.com/yunpeng1998/TextIR) |
| [**Improving Cross-modal Alignment for Text-Guided Image Inpainting**](https://aclanthology.org/2023.eacl-main.250/) | EACL | 2023-01 | — |
| [**Imagen Editor and EditBench: Advancing and Evaluating Text-Guided Image Inpainting**](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Imagen_Editor_and_EditBench_Advancing_and_Evaluating_Text-Guided_Image_Inpainting_CVPR_2023_paper.html) ‡ | CVPR | 2022-12 | — |
| [**SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_SmartBrush_Text_and_Shape_Guided_Object_Inpainting_With_Diffusion_Model_CVPR_2023_paper.html) ‡ | CVPR | 2022-12 | — |
| [**Unbiased Multi-Modality Guidance for Image Inpainting**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5256_ECCV_2022_paper.php) *baseline* | ECCV | 2022-08 | [GitHub](https://github.com/yeates/MMT)<br>![Stars](https://img.shields.io/github/stars/yeates/MMT.svg?style=social&label=Star) |
| [**NÜWA-LIP: Language-guided Image Inpainting with Defect-free VQGAN**](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_NUWA-LIP_Language-Guided_Image_Inpainting_With_Defect-Free_VQGAN_CVPR_2023_paper.html) | CVPR | 2022-02 | — |
| [**Text-Guided Neural Image Inpainting**](https://arxiv.org/abs/2004.03212) | [ACM MM](https://doi.org/10.1145/3394171.3414017) | 2020-04 | [GitHub](https://github.com/idealwhite/TDANet) |

[↑ Browse](#top)

<a id="fusion"></a>

### 4.2 Image fusion · 70

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**FusionArbiter: Evidence-Constrained Agentic Reasoning for Reliable Remote Sensing Image Fusion**](https://arxiv.org/abs/2612.00848) † | arXiv | 2026-12 | — |
| [**Beyond Resemblance: Image Fusion Reimagined**](https://arxiv.org/abs/2611.25453) | arXiv | 2026-11 | — |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) | arXiv | 2026-11 | — |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) | arXiv | 2026-11 | — |
| [**ProtoFusion: Protocol-Guided Prompt Refinement for Generative Infrared and Visible Image Fusion**](https://arxiv.org/abs/2611.02877) | arXiv | 2026-11 | [Project](https://erfect2020.github.io/ProtoFusion/) |
| [**Text-Guided Semantic Gating Network Incorporated with Degradation Mask for Infrared-Visible Image Fusion**](https://openalex.org/works/W7225456016) | [ICIG](https://doi.org/10.1007/978-981-92-7192-4_4) | 2026-11 | — |
| [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) | NeurIPS | 2026-11 | [GitHub](https://github.com/ChenDoubleJ/V2VFusion) |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) | NeurIPS | 2026-09 | — |
| [**EvoASF: Text guided evolutionary adaptive fusion for human preference aligned infrared visible image fusion**](https://openalex.org/works/W7214338450) | [Knowledge-Based Systems](https://doi.org/10.1016/j.knosys.2026.117087) | 2026-09* | — |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://doi.org/10.55092/aias20260008) | AIAS | 2026-09 | — |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) | arXiv | 2026-08 | — |
| [**ConFusion: Continuous Fusion Space Learning for Fine-Grained Controllable Infrared and Visible Image Fusion**](https://arxiv.org/abs/2607.23600) | [ACM MM](https://doi.org/10.1145/3767308.3836300) | 2026-07 | [GitHub](https://github.com/HeyufeiAnto/Confusion) |
| [**PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared–Visible Image Fusion**](https://arxiv.org/abs/2612.14971) | [IoT-J](https://doi.org/10.1109/jiot.2026.3711070) | 2026-07* | [GitHub](https://github.com/liujianpu/PTFuse) |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) | arXiv | 2026-06 | — |
| [**Text-Driven Fusion for Infrared and Visible Images: Achieving Image Scene Adaptation on Hyperbolic Space**](https://icml.cc/virtual/2026/poster/62712) | ICML | 2026-06 | [GitHub](https://github.com/Shaoyun2023/TEDFusion) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) † | arXiv | 2026-05 | — |
| [**Degradation-Resistant Infrared-Visible Image Fusion With Auto-Generated Textual Objectives and Embedded Contrastive Learning**](https://openalex.org/works/W7161578262) | [T-ITS](https://doi.org/10.1109/tits.2026.3691773) | 2026-05* | [GitHub](https://github.com/wyhlaowang/AutoFuse) |
| [**Fusion in Your Way: Aligning Image Fusion with Heterogeneous Demands via Direct Preference Optimization**](https://openaccess.thecvf.com/content/CVPR2026/html/Su_Fusion_in_Your_Way_Aligning_Image_Fusion_with_Heterogeneous_Demands_CVPR_2026_paper.html) | CVPR | 2026-05 | [GitHub](https://github.com/suweijian1996/DPOFusion) |
| [**Infrared and Visible Image Fusion With Language-Driven Loss and Knowledge Distillation**](https://openalex.org/works/W7160899277) | [TNNLS](https://doi.org/10.1109/tnnls.2026.3688448) | 2026-05 | [GitHub](https://github.com/wyhlaowang/LDFusion) |
| [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) | arXiv | 2026-04 | [GitHub](https://github.com/yc-cui/LLaRS) |
| [**EvaNet: Toward More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://arxiv.org/abs/2604.02896) † | [TPAMI](https://doi.org/10.1109/tpami.2026.3681958) | 2026-04 | [Project](https://github.com/AWCXV/EvaNet) |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://openalex.org/works/W7138055605) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38261) | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| [**Diff-MEF: Cross-Modal Diffusion Framework With Text Prompts and Semantic Perception for Multi-Exposure Image Fusion**](https://openalex.org/works/W7140125290) | [TIP](https://doi.org/10.1109/tip.2026.3674682) | 2026-03* | [GitHub](https://github.com/hanna-xu/Diff-MEF) |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://openalex.org/works/W7134931111) | [Signal Processing](https://doi.org/10.1016/j.sigpro.2026.110590) | 2026-03* | — |
| [**DLPFusion: Natural Language Prompted Infrared and Visible Image Fusion in Drone Scenarios**](https://openalex.org/works/W7130364508) | [Mobile Networks and Applications](https://doi.org/10.1007/s11036-026-02495-8) | 2026-02 | — |
| [**Multi-Grained Text-Guided Image Fusion for Multi-Exposure and Multi-Focus Scenarios**](https://openaccess.thecvf.com/content/WACV2026/html/Tang_Multi-Grained_Text-Guided_Image_Fusion_for_Multi-Exposure_and_Multi-Focus_Scenarios_WACV_2026_paper.html) | WACV | 2025-12 | — |
| [**Towards Unified Semantic and Controllable Image Fusion: A Diffusion Transformer Approach**](https://arxiv.org/abs/2512.07170) | [TPAMI](https://doi.org/10.1109/tpami.2025.3642842) | 2025-12 | [GitHub](https://github.com/Henry-Lee-real/DiTFuse) |
| [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://arxiv.org/abs/2511.10896) | [AAAI](https://doi.org/10.1609/aaai.v40i7.37451) | 2025-11 | [GitHub](https://github.com/Jiabo-Liu/CLIPPan) |
| [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://arxiv.org/abs/2511.12525) | [AAAI](https://doi.org/10.1609/aaai.v40i8.37548) | 2025-11 | [GitHub](https://github.com/doudou845133/MdaIF) |
| [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) | Scientific Reports | 2025-11 | [Data](https://github.com/Young-spec-design/Image-Fusion-Network/releases/tag/ImageData) |
| [**Text-Guided Channel Perturbation and Pre-Trained Knowledge Integration for Unified Multi-Modality Image Fusion**](https://arxiv.org/abs/2511.12432) | [AAAI](https://doi.org/10.1609/aaai.v40i8.37581) | 2025-11 | [GitHub](https://github.com/ixilai/UP-Fusion) |
| [**Text-Guided Semantic Alignment Network With Spatial-Frequency Interaction for Infrared-Visible Image Fusion Under Extreme Illumination**](https://openalex.org/works/W4416649690) | [TIP](https://doi.org/10.1109/tip.2025.3635048) | 2025-11* | [GitHub](https://github.com/WentaoLi-CV/TSANet) |
| [**A VLM guided network coupling degradation modeling for degradation aware infrared and visible image fusion**](https://www.nature.com/articles/s41598-026-38181-8) · VGDCFusion | Scientific Reports | 2025-10 | [GitHub](https://github.com/Lmmh058/VGDCFusion) |
| [**Dual-Domain Perspective on Degradation-Aware Fusion: A VLM-Guided Robust Infrared and Visible Image Fusion Framework**](https://arxiv.org/abs/2509.05000) | [Infrared Physics &amp; Technology](https://doi.org/10.1016/j.infrared.2026.106561) | 2025-09 | — |
| [**RIS-FUSION: Rethinking Text-Driven Infrared and Visible Image Fusion from the Perspective of Referring Image Segmentation**](https://arxiv.org/abs/2509.12710) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11460485) | 2025-09 | [GitHub](https://github.com/SijuMa2003/RIS-FUSION) |
| [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://arxiv.org/abs/2508.16881) | [TIP](https://doi.org/10.1109/tip.2026.3690324) | 2025-08 | [GitHub](https://github.com/Feecuin/AWM-Fuse) |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) | arXiv | 2025-08 | — |
| [**TextMEF: Text-guided Prompt Learning for Multi-exposure Image Fusion**](https://www.ijcai.org/proceedings/2025/175) | IJCAI | 2025-08 | — |
| [**Enhancing infrared-visible image fusion via text-guided adaptive feature integration**](https://www.researchsquare.com/article/rs-6809147/latest.pdf) | [Multimedia Systems](https://doi.org/10.1007/s00530-025-02069-w) | 2025-07 | [GitHub](https://github.com/VCMHE/TGAF) |
| [**Transformer-based infrared and visible image fusion with language-driven loss**](https://openalex.org/works/W4407744346) | [IJAHUC](https://doi.org/10.1504/ijahuc.2025.147567) | 2025-07 | — |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://openalex.org/works/W4411631837) | [ICMR](https://doi.org/10.1145/3731715.3733439) | 2025-06 | — |
| [**Textual Semantic Guidance for Infrared and Visible Image Fusion**](https://www.ejournal.org.cn/en/article/doi/10.12263/DZXB.20250906/) | Acta Electronica Sinica | 2025-06 | — |
| [**Vision-Language Model Priors-Driven State Space Model for Infrared-Visible Image Fusion**](https://openalex.org/works/W4411143109) | [SPL](https://doi.org/10.1109/lsp.2025.3578250) | 2025-06 | — |
| [**OmniFuse: Composite Degradation-Robust Image Fusion with Language-Driven Semantics**](https://openalex.org/works/W4410226793) | [TPAMI](https://doi.org/10.1109/tpami.2025.3568433) | 2025-05 | [GitHub](https://github.com/HaoZhang1018/OmniFuse) |
| [**Distilling Textual Priors From LLM to Efficient Image Fusion**](https://arxiv.org/abs/2504.07029) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3626414) | 2025-04 | [GitHub](https://github.com/Zirconium233/DTPF) |
| [**DreamFuse: Adaptive Image Fusion with Diffusion Transformer**](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_DreamFuse_Adaptive_Image_Fusion_with_Diffusion_Transformer_ICCV_2025_paper.html) | ICCV | 2025-04 | [GitHub](https://github.com/LL3RD/DreamFuse-Code) |
| [**Robust Fusion Controller: Degradation-Aware Image Fusion with Fine-Grained Language Instructions**](https://arxiv.org/abs/2504.05795) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38240) | 2025-04 | [GitHub](https://github.com/HaoZhang1018/RFC) |
| [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) | NeurIPS | 2025-03 | [GitHub](https://github.com/Linfeng-Tang/ControlFusion) |
| [**Language-Depth Navigated Thermal and Visible Image Fusion**](https://arxiv.org/abs/2503.08676) | arXiv | 2025-03 | — |
| [**MMAIF: Multi-task and Multi-degradation All-in-One for Image Fusion with Language Guidance**](https://openaccess.thecvf.com/content/ICCV2025/html/Cao_MMAIF_Multi-task_and_Multi-degradation_All-in-One_for_Image_Fusion_with_Language_ICCV_2025_paper.html) | ICCV | 2025-03 | [Project](https://github.com/294coder/MMAIF) |
| [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://openalex.org/works/W4408518531) · MTG-Fusion | [IJCV](https://doi.org/10.1007/s11263-025-02409-3) | 2025-03 | [GitHub](https://github.com/zhaolb4080/MTG-Fusion) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://openalex.org/works/W4408351905) | [ICASSP](https://doi.org/10.1109/icassp49660.2025.10889309) | 2025-03 | — |
| [**MGFusion: a multimodal large language model-guided information perception for infrared and visible image fusion**](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2024.1521603/full) | Front. Neurorobot. | 2024-12 | — |
| [**Text-DiFuse: An interactive multi-modal image fusion framework based on text-modulated diffusion model**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45e409b46bebd648e9041a628a1a9964-Abstract-Conference.html) | NeurIPS | 2024-10 | [GitHub](https://github.com/Leiii-Cao/Text-DiFuse) |
| [**Diff-IF: Multi-modality image fusion via diffusion model with fusion knowledge prior**](https://openalex.org/works/W4396621108) *baseline* | [Information Fusion](https://doi.org/10.1016/j.inffus.2024.102450) | 2024-05 | [GitHub](https://github.com/XunpengYi/Diff-IF)<br>![Stars](https://img.shields.io/github/stars/XunpengYi/Diff-IF.svg?style=social&label=Star) |
| [**Text-IF: Leveraging Semantic Text Guidance for Degradation-Aware and Interactive Image Fusion**](https://openaccess.thecvf.com/content/CVPR2024/html/Yi_Text-IF_Leveraging_Semantic_Text_Guidance_for_Degradation-Aware_and_Interactive_Image_CVPR_2024_paper.html) | CVPR | 2024-03 | [GitHub](https://github.com/XunpengYi/Text-IF) |
| [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) · FILM | ICML | 2024-02 | [GitHub](https://github.com/Zhaozixiang1228/IF-FILM) |
| [**Infrared and Visible Image Fusion with Language-Driven Loss in CLIP Embedding Space**](https://arxiv.org/abs/2402.16267) | [ACM MM](https://doi.org/10.1145/3746027.3755182) | 2024-02 | [GitHub](https://github.com/wyhlaowang/LDFusion) |
| [**From Text to Pixels: A Context-Aware Semantic Synergy Solution for Infrared and Visible Image Fusion**](https://arxiv.org/abs/2401.00421) | arXiv | 2023-12 | — |
| [**TextFusion: Unveiling the power of textual semantics for controllable image fusion**](https://arxiv.org/abs/2312.14209) | [Information Fusion](https://doi.org/10.1016/j.inffus.2024.102790) | 2023-12 | [GitHub](https://github.com/AWCXV/TextFusion) |
| [**MetaFusion: Infrared and Visible Image Fusion via Meta-Feature Embedding From Object Detection**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_MetaFusion_Infrared_and_Visible_Image_Fusion_via_Meta-Feature_Embedding_From_CVPR_2023_paper.html) *baseline* | CVPR | 2023-06 | [GitHub](https://github.com/wdzhao123/MetaFusion)<br>![Stars](https://img.shields.io/github/stars/wdzhao123/MetaFusion.svg?style=social&label=Star) |
| [**MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion**](https://hanna-xu.github.io/files/TPAMI_MURF.pdf) *baseline* | TPAMI | 2023-06 | [GitHub](https://github.com/hanna-xu/MURF)<br>![Stars](https://img.shields.io/github/stars/hanna-xu/MURF.svg?style=social&label=Star) |
| [**DDFM: Denoising Diffusion Model for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DDFM_Denoising_Diffusion_Model_for_Multi-Modality_Image_Fusion_ICCV_2023_paper.html) *baseline* | ICCV | 2023-03 | [GitHub](https://github.com/Zhaozixiang1228/MMIF-DDFM)<br>![Stars](https://img.shields.io/github/stars/Zhaozixiang1228/MMIF-DDFM.svg?style=social&label=Star) |
| [**CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) *baseline* | CVPR | 2022-11 | [GitHub](https://github.com/Zhaozixiang1228/MMIF-CDDFuse)<br>![Stars](https://img.shields.io/github/stars/Zhaozixiang1228/MMIF-CDDFuse.svg?style=social&label=Star) |
| [**ReCoNet: Recurrent Correction Network for Fast and Efficient Multi-Modality Image Fusion**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3864_ECCV_2022_paper.php) *baseline* | ECCV | 2022-10 | [GitHub](https://github.com/dlut-dimt/ReCoNet)<br>![Stars](https://img.shields.io/github/stars/dlut-dimt/ReCoNet.svg?style=social&label=Star) |
| [**Unsupervised Misaligned Infrared and Visible Image Fusion via Cross-Modality Image Generation and Registration**](https://www.ijcai.org/proceedings/2022/487) *baseline* | IJCAI | 2022-05 | [GitHub](https://github.com/wdhudiekou/UMF-CMGR)<br>![Stars](https://img.shields.io/github/stars/wdhudiekou/UMF-CMGR.svg?style=social&label=Star) |
| [**PIAFusion: A progressive infrared and visible image fusion network based on illumination aware**](https://openalex.org/works/W4220893768) *baseline* | [Information Fusion](https://doi.org/10.1016/j.inffus.2022.03.007) | 2022-03 | [GitHub](https://github.com/Linfeng-Tang/PIAFusion)<br>![Stars](https://img.shields.io/github/stars/Linfeng-Tang/PIAFusion.svg?style=social&label=Star) |
| [**Target-Aware Dual Adversarial Learning and a Multi-Scenario Multi-Modality Benchmark To Fuse Infrared and Visible for Object Detection**](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) *baseline* | CVPR | 2022-03 | [GitHub](https://github.com/JinyuanLiu-CV/TarDAL)<br>![Stars](https://img.shields.io/github/stars/JinyuanLiu-CV/TarDAL.svg?style=social&label=Star) |
| [**U2Fusion: A Unified Unsupervised Image Fusion Network**](https://hanna-xu.github.io/files/TPAMI_U2Fusion.pdf) *baseline* | TPAMI | 2020-07 | [GitHub](https://github.com/hanna-xu/U2Fusion)<br>![Stars](https://img.shields.io/github/stars/hanna-xu/U2Fusion.svg?style=social&label=Star) |
| [**Real-MFF: A large realistic multi-focus image dataset with ground truth**](https://discovery.ucl.ac.uk/id/eprint/10106972/7/Xue_1-s2.0-S0167865520303007-main.pdf) † | PRL | 2020-03 | [Data](https://github.com/Zancelot/Real-MFF) |

[↑ Browse](#top)

<a id="medical"></a>

### 4.3 Medical imaging · 59

The parallel MRI planning paper uses an LLM to formulate a reconstruction plan. Its training setup is unspecified.

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Clinical Prompt-Guided Region-Adaptive Low-quality Fundus Image Enhancement with Uncertainty-Aware Fusion**](https://arxiv.org/abs/2612.17867) | arXiv | 2026-12 | — |
| [**EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement**](https://arxiv.org/abs/2612.16763) | arXiv | 2026-12 | — |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) | arXiv | 2026-11 | — |
| [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/measure-before-you-repair) |
| [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) † | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/agentic-ct-iqa) |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) | [ECCVW](https://medfmb.github.io/) | 2026-10 | — |
| [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) | arXiv | 2026-10 | [GitHub](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) | NeurIPS | 2026-09 | — |
| [**TAIR: Text-Guided Adaptive Prompt Refinement for Coarse-to-Fine all-in-One Medical Image Restoration**](https://openalex.org/works/W7214276352) | [MICCAI](https://doi.org/10.1007/978-3-032-38179-8_52) | 2026-09 | — |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) | arXiv | 2026-08 | — |
| [**Agentic Autoresearch for CT Reconstruction**](https://arxiv.org/abs/2607.22824) † | arXiv | 2026-07 | [GitHub](https://github.com/akmaier/Agent4CT)<br>![Stars](https://img.shields.io/github/stars/akmaier/Agent4CT.svg?style=social&label=Star) |
| [**All-In-One medical image restoration via Text-Guided prompting and Dual-Domain modeling**](https://openalex.org/works/W7164741797) | [Information Fusion](https://doi.org/10.1016/j.inffus.2026.104558) | 2026-06* | [GitHub](https://github.com/gluucose/UniMedIR) |
| [**LLM-Guided Secure Federated Visual Prompts with Deep Unfolding for MRI Reconstruction**](https://openalex.org/works/W7164830863) † | [ICMR](https://doi.org/10.1145/3805622.3810571) | 2026-06 | — |
| [**Voice-controlled super-resolution ultrasound imaging and reporting powered by multimodal large language models**](https://doi.org/10.1038/s41746-026-02924-8) | npj Digital Medicine | 2026-06 | — |
| [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) † | CVPRW | 2026-05 | [GitHub](https://github.com/yousranb/CT-DEGRADBENCH) |
| [**Leveraging Text-Modulated Semantic Guidance for Low-Light Endoscopic Image Enhancement**](https://openalex.org/works/W7161710849) | [TMI](https://doi.org/10.1109/tmi.2026.3694909) | 2026-05* | — |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) | arXiv | 2026-03 | — |
| [**Real-world unified denoising for multi-organ fast MRI: a large-scale prospective validation**](https://www.nature.com/articles/s41746-026-02548-y) | npj Digital Medicine | 2026-03 | [GitHub](https://github.com/cgqzsyc/Real-world_MRI_Denoising) |
| [**Semantic Prior Embedding for Language-Guided Medical Image Reconstruction Quality Enhancement**](https://openalex.org/works/W7203998002) | [BIC](https://doi.org/10.1145/3809986.3810128) | 2026-03 | — |
| [**Text-guided medical image fusion using unbalanced optimal transport: Semantic alignment and cross-modal interaction**](https://openalex.org/works/W7134931111) | [Signal Processing](https://doi.org/10.1016/j.sigpro.2026.110590) | 2026-03* | — |
| [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) † | CVPR | 2026-02 | [GitHub](https://github.com/FluoCLIP/FluoCLIP) |
| [**Text Controllable PET Image Denoising**](https://arxiv.org/abs/2601.20990) | [SPIE](https://doi.org/10.1117/12.3085804) | 2026-01 | — |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) | arXiv | 2026-01 | [Project](https://github.com/cipi666/VLDUN) |
| [**On the Utility of Foundation Models for Fast MRI: Vision-Language-Guided Image Reconstruction**](https://arxiv.org/abs/2511.19641) | [Magn. Reson. Med.](https://doi.org/10.1002/mrm.70374) | 2025-11 | — |
| [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) † | arXiv | 2025-11 | [GitHub](https://github.com/itu-biai/medsiglip-ldct-iqa) |
| [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) | NeurIPS | 2025-07 | [GitHub](https://github.com/taco-group/4KAgent) |
| [**AgentMRI: A Vison Language Model-Powered AI System for Self-regulating MRI Reconstruction with Multiple Degradations**](https://openalex.org/works/W4412563195) | [J. Imaging Inform. Med.](https://doi.org/10.1007/s10278-025-01617-0) | 2025-07 | — |
| [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://arxiv.org/abs/2507.06140) | [TRPMS](https://doi.org/10.1109/trpms.2025.3638141) | 2025-07 | [GitHub](https://github.com/hao1635/LangMamba) |
| [**SurgVisAgent: Multimodal Agentic Model for Versatile Surgical Visual Enhancement**](https://arxiv.org/abs/2507.02252) | arXiv | 2025-07 | — |
| [**CT-MIE: Computed Tomography Multi-Task Image Enhancement via Vision-Language Model**](https://openalex.org/works/W4415707877) | [ICME](https://doi.org/10.1109/icme59968.2025.11209378) | 2025-06 | [Project](https://github.com/zyc-123/CT-MIE) |
| [**STGFuse: Semantic Text-Guided Medical Image Fusion with Interactive Degradation Handling**](https://openalex.org/works/W4411631837) | [ICMR](https://doi.org/10.1145/3731715.3733439) | 2025-06 | — |
| [**Taming Stable Diffusion for Computed Tomography Blind Super-Resolution**](https://arxiv.org/abs/2506.11496) | [MICCAI WS](https://doi.org/10.1007/978-3-032-07845-2_7) | 2025-06 | — |
| [**AgentPolyp: Accurate Polyp Segmentation via Image Enhancement Agent**](https://arxiv.org/abs/2504.10978) | [SPL](https://doi.org/10.1109/lsp.2025.3591721) | 2025-04 | — |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) | arXiv | 2025-03 | — |
| [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://openalex.org/works/W4408518531) · MTG-Fusion | [IJCV](https://doi.org/10.1007/s11263-025-02409-3) | 2025-03 | [GitHub](https://github.com/zhaolb4080/MTG-Fusion) |
| [**Patient-Level Anatomy Meets Scanning-Level Physics: Personalized Federated Low-Dose CT Denoising Empowered by Large Language Model**](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Patient-Level_Anatomy_Meets_Scanning-Level_Physics_Personalized_Federated_Low-Dose_CT_Denoising_CVPR_2025_paper.html) | CVPR | 2025-03 | [GitHub](https://github.com/Zi-YuanYang/SCAN-PhysFed) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://openalex.org/works/W4408351905) | [ICASSP](https://doi.org/10.1109/icassp49660.2025.10889309) | 2025-03 | — |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://openalex.org/works/W4408223246) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3545795) | 2025-03 | — |
| [**HealthGPT: A Medical Large Vision-Language Model for Unifying Comprehension and Generation via Heterogeneous Knowledge Adaptation**](https://proceedings.mlr.press/v267/lin25n.html) | ICML | 2025-02 | [GitHub](https://github.com/ZJU4HealthCare/HealthGPT) |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) | arXiv | 2025-02 | — |
| [**Text-DiFuse: An interactive multi-modal image fusion framework based on text-modulated diffusion model**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45e409b46bebd648e9041a628a1a9964-Abstract-Conference.html) | NeurIPS | 2024-10 | [GitHub](https://github.com/Leiii-Cao/Text-DiFuse) |
| [**DuDoCROP: Dual-Domain CLIP-Assisted Residual Optimization Perception Model for CT Metal Artifact Reduction**](https://arxiv.org/abs/2408.14342) | [TRPMS](https://doi.org/10.1109/trpms.2025.3628646) | 2024-08 | — |
| [**Intelligent Agent Planning for Optimizing Parallel MRI Reconstruction via A Large Language Model**](https://openalex.org/works/W4405491882) | [EMBC](https://doi.org/10.1109/embc53108.2024.10782629) | 2024-07 | — |
| [**MiniGPT-Med: A Unified Vision-Language Model for Radiology Image Understanding**](https://arxiv.org/abs/2407.04106) † | [TMLR](https://openreview.net/forum?id=NenHFEg1Di) | 2024-07 | [GitHub](https://github.com/Vision-CAIR/MiniGPT-Med)<br>![Stars](https://img.shields.io/github/stars/Vision-CAIR/MiniGPT-Med.svg?style=social&label=Star) |
| [**Diff-IF: Multi-modality image fusion via diffusion model with fusion knowledge prior**](https://openalex.org/works/W4396621108) *baseline* | [Information Fusion](https://doi.org/10.1016/j.inffus.2024.102450) | 2024-05 | [GitHub](https://github.com/XunpengYi/Diff-IF) |
| [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://arxiv.org/abs/2403.06128) | [BIBM](https://doi.org/10.1109/bibm62325.2024.10822519) | 2024-03 | [GitHub](https://github.com/hao1635/LEDA) |
| [**Transfer CLIP for Generalizable Image Denoising**](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Transfer_CLIP_for_Generalizable_Image_Denoising_CVPR_2024_paper.html) · CLIPDenoising | CVPR | 2024-03 | [GitHub](https://github.com/alwaysuu/CLIPDenoising) |
| [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) · FILM | ICML | 2024-02 | [GitHub](https://github.com/Zhaozixiang1228/IF-FILM) |
| [**Controllable Text-to-Image Synthesis for Multi-Modality MR Images**](https://openaccess.thecvf.com/content/WACV2024/html/Kim_Controllable_Text-to-Image_Synthesis_for_Multi-Modality_MR_Images_WACV_2024_paper.html) ‡ | WACV | 2024-01 | — |
| [**LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html) † | NeurIPS | 2023-06 | [GitHub](https://github.com/microsoft/LLaVA-Med) |
| [**MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion**](https://hanna-xu.github.io/files/TPAMI_MURF.pdf) *baseline* | TPAMI | 2023-06 | [GitHub](https://github.com/hanna-xu/MURF) |
| [**DDFM: Denoising Diffusion Model for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DDFM_Denoising_Diffusion_Model_for_Multi-Modality_Image_Fusion_ICCV_2023_paper.html) *baseline* | ICCV | 2023-03 | [GitHub](https://github.com/Zhaozixiang1228/MMIF-DDFM) |
| [**CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) *baseline* | CVPR | 2022-11 | [GitHub](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) |
| [**Making the Most of Text Semantics to Improve Biomedical Vision-Language Processing**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1557_ECCV_2022_paper.php) † | ECCV | 2022-04 | [GitHub](https://github.com/microsoft/hi-ml/tree/main/hi-ml-multimodal)<br>![Stars](https://img.shields.io/github/stars/microsoft/hi-ml.svg?style=social&label=Star) |
| [**PubMedCLIP: How Much Does CLIP Benefit Visual Question Answering in the Medical Domain?**](https://aclanthology.org/2023.findings-eacl.88/) † | EACL Findings | 2021-12 | [GitHub](https://github.com/sarahESL/PubMedCLIP)<br>![Stars](https://img.shields.io/github/stars/sarahESL/PubMedCLIP.svg?style=social&label=Star) |
| [**Low-dose CT image and projection dataset**](https://pmc-oa-opendata.s3.amazonaws.com/PMC7985836.1/PMC7985836.1.txt) † | [Medical Physics](https://doi.org/10.1002/mp.14594) | 2020-11 | [Data](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) |
| [**U2Fusion: A Unified Unsupervised Image Fusion Network**](https://hanna-xu.github.io/files/TPAMI_U2Fusion.pdf) *baseline* | TPAMI | 2020-07 | [GitHub](https://github.com/hanna-xu/U2Fusion) |
| [**LoDoPaB-CT, a benchmark dataset for low-dose computed tomography reconstruction**](https://www.nature.com/articles/s41597-021-00893-z) † | Scientific Data | 2019-10 | [GitHub](https://github.com/jleuschn/lodopab_tech_ref)<br>![Stars](https://img.shields.io/github/stars/jleuschn/lodopab_tech_ref.svg?style=social&label=Star) |
| [**Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge**](https://pmc-oa-opendata.s3.amazonaws.com/PMC5656004.1/PMC5656004.1.txt) † | [Medical Physics](https://doi.org/10.1002/mp.12345) | 2017-10 | [Data](https://www.aapm.org/grandchallenge/lowdosect/) |

[↑ Browse](#top)

<a id="domains"></a>

### 4.4 Remote sensing, video and 3D data · 107

**2026**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**AgentReconArena: Benchmarking VLM Agents on 3D Reconstruction**](https://arxiv.org/abs/2612.15179) † | arXiv | 2026-12 | [Project](https://agentreconarena.github.io/) |
| [**ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation**](https://arxiv.org/abs/2612.18421) | arXiv | 2026-12 | — |
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) † | arXiv | 2026-12 | — |
| [**Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering**](https://arxiv.org/abs/2612.14084) | arXiv | 2026-12 | [Project](https://xupaya.github.io/dragent/) |
| [**FusionArbiter: Evidence-Constrained Agentic Reasoning for Reliable Remote Sensing Image Fusion**](https://arxiv.org/abs/2612.00848) † | arXiv | 2026-12 | — |
| [**Mathes: Multi-Agent Tool Harness Framework with Evolving Strategies for Agentic Single-view 3D Reconstruction**](https://arxiv.org/abs/2612.10899) | arXiv | 2026-12 | [GitHub](https://github.com/adamcwan/mathes) |
| [**PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents**](https://arxiv.org/abs/2612.17240) | arXiv | 2026-12 | [Project](https://yuxuan-xue.com/prima/) |
| [**SHARP: A Self-Improving Hyperspectral Agent for Restoration and Planning**](https://arxiv.org/abs/2612.07138) | arXiv | 2026-12 | [GitHub](https://github.com/ZhehuiWu/SHARP) |
| [**VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification**](https://arxiv.org/abs/2612.02631) ‡ | arXiv | 2026-12 | — |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) † | arXiv | 2026-11 | — |
| [**Beyond Appearance: Evidence-Guided Programmatic 3D Scene Reconstruction with Agentic Lighting Reasoning**](https://arxiv.org/abs/2611.24565) | arXiv | 2026-11 | [GitHub](https://github.com/lyf1212/LightHarness_Code) |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) | arXiv | 2026-11 | — |
| [**CoAgent3D: Relation-Guided Cooperative Repair for Agentic 3D Scene Reconstruction**](https://arxiv.org/abs/2611.41251) | arXiv | 2026-11 | [GitHub](https://github.com/NJU3DV-HumanoidGroup/CoAgent3D) |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) | arXiv | 2026-11 | — |
| [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) | arXiv | 2026-11 | [GitHub](https://github.com/itu-biai/measure-before-you-repair) |
| [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://neurips.cc/virtual/2026/poster/153740) | NeurIPS | 2026-11 | [GitHub](https://github.com/ChenDoubleJ/V2VFusion) |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) ‡ | arXiv | 2026-11 | [Project](https://bg3495.github.io/vira/) |
| [**Zero-Shot Benchmarking of Unified Multimodal Models for Shallow-Water UAV Image Distortion Assessment and Restoration**](https://arxiv.org/abs/2611.09740) † | arXiv | 2026-11 | — |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) | arXiv | 2026-10 | — |
| [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) † | arXiv | 2026-10 | [GitHub](https://github.com/lolo123-123/VGCap) |
| [**CADFather: Autonomous CAD Reconstruction through Coordinated Tool Use**](https://arxiv.org/abs/2610.09127) ‡ | arXiv | 2026-10 | [GitHub](https://github.com/kulibinai/cadfather) |
| [**Composable CAD: Sketch-to-CAD Program Synthesis in Parts**](https://arxiv.org/abs/2611.01165) ‡ | arXiv | 2026-10 | — |
| [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) | arXiv | 2026-10 | [GitHub](https://github.com/heli-qi/EORestore-Agent) |
| [**Explicit Regional Representations For Video Quality Assessment**](https://arxiv.org/abs/2610.36978) † | arXiv | 2026-10 | — |
| [**From Static Models to Editable CAD: A Design-Intent-Aware Framework for Reverse Parametrization**](https://arxiv.org/abs/2611.00777) ‡ | arXiv | 2026-10 | — |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) ‡ | arXiv | 2026-10 | — |
| [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://arxiv.org/abs/2610.08698) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3835531) | 2026-10 | [GitHub](https://github.com/ggaojian/PrimitiveCAD) |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) ‡ | arXiv | 2026-09 | — |
| [**Agentic Multimodal Models for Environmental Hyperspectral Unmixing**](https://arxiv.org/abs/2609.01289) ‡ | arXiv | 2026-09 | — |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) † | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**AgenticCADedit: A Stateful, Tool-Mediated Agentic Approach to Multimodal 3D CAD Editing**](https://arxiv.org/abs/2609.29621) ‡ | arXiv | 2026-08 | [GitHub](https://github.com/agenticCADedit/agenticCADedit) |
| [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) † | AAAI 2027 (accepted) | 2026-08 | [GitHub](https://github.com/jyfu-vcl/CodecArena_public) |
| [**Hand-drawn sketch to parametric 3D CAD using a multimodal LLM and an intermediate representation**](https://openalex.org/works/W7212394284) ‡ | [IJAMT](https://link.springer.com/article/10.1007/s00170-026-19035-z) | 2026-08 | — |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://arxiv.org/abs/2608.24020) ‡ | [ACM MM](https://doi.org/10.1145/3767308.3836503) | 2026-08 | — |
| [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) † | arXiv | 2026-08 | [GitHub](https://github.com/jzhws/LLaVA-Assessor) |
| [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) ‡ | arXiv | 2026-08 | [GitHub](https://github.com/Cad-Kernel/MIRAGE-CAD) |
| [**OmniVR: Audio-Video Conditional Generation for Archival Footage Restoration**](https://arxiv.org/abs/2608.04224) | arXiv | 2026-08 | [GitHub](https://github.com/xin1u/OminiVR) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) † | arXiv | 2026-08 | — |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) | arXiv | 2026-08 | — |
| [**CompressedVQA-AEV: Full-Reference and No-Reference Quality Assessment Models for Asymmetric Encoded Videos**](https://arxiv.org/abs/2607.04606) † | arXiv | 2026-07 | [Project](https://github.com/sunwei925/CompressedVQA-AEV) |
| [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://arxiv.org/abs/2607.27898) | [ISPRS JPRS](https://doi.org/10.1016/j.isprsjprs.2026.07.028) | 2026-07 | [GitHub](https://github.com/zzaiyan/CoRE-UIR) |
| [**DiffCVE: Diffusion-based Compressed Video Enhancement**](https://arxiv.org/abs/2607.07195) | arXiv | 2026-07 | [GitHub](https://github.com/wqmaker/DiffCVE) |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) ‡ | arXiv | 2026-07 | — |
| [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) † | arXiv | 2026-07 | [GitHub](https://github.com/sunwei925/DroneIQA-VLE) |
| [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) ‡ | arXiv | 2026-07 | [GitHub](https://github.com/drdecurto/LLMforge) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://arxiv.org/abs/2607.16742) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3716410) | 2026-07 | — |
| [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) ‡ | ASME IDETC/CIE | 2026-07 | [GitHub](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**SpatialQ: Understanding 3D Gaussian Splatting Scene Quality via Visual-based MLLM**](https://arxiv.org/abs/2607.26595) † | arXiv | 2026-07 | — |
| [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://arxiv.org/abs/2606.07938) † | [QoMEX](https://doi.org/10.1109/qomex69967.2026.11618383) | 2026-06 | [GitHub](https://github.com/swarna96/DAL-PCQA) |
| [**Inverting the Streaming-Diffusion Bottleneck: Video-Rate MLLM-Conditioned Edit Diffusion on a Consumer GPU**](https://arxiv.org/abs/2606.05981) ‡ | arXiv | 2026-06 | [GitHub](https://github.com/otanl/dreamlite-stream) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) ‡ | EMNLP | 2026-06 | — |
| [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://arxiv.org/abs/2606.16401) | [BMVC](https://doi.org/10.5244/c.40.175) | 2026-06 | [GitHub](https://github.com/batuhanntosun/RG-FVR) |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) ‡ | arXiv | 2026-06 | — |
| [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) † | NeurIPS | 2026-05 | [GitHub](https://github.com/Zhong-Chenchen/SenseBench)<br>![Stars](https://img.shields.io/github/stars/Zhong-Chenchen/SenseBench.svg?style=social&label=Star) |
| [**A Unified Foundation Model for All-in-One Multi-Modal Remote Sensing Image Restoration and Fusion with Language Prompting**](https://arxiv.org/abs/2604.05629) | arXiv | 2026-04 | [GitHub](https://github.com/yc-cui/LLaRS) |
| [**GenSmoke-GS: A Multi-Stage Method for Novel View Synthesis from Smoke-Degraded Images Using a Generative Model**](https://arxiv.org/abs/2604.03039) | arXiv · NTIRE report | 2026-04 | [GitHub](https://github.com/plbbl/GenSmoke-GS) |
| [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) † | arXiv | 2026-04 | [GitHub](https://github.com/wesar1/UniEditBench) |
| [**CO²IF: Language-Bridging Hyperspectral-Multispectral Image Fusion with Coordinated and Cross-modal Optimal Transport**](https://openalex.org/works/W7138055605) | [AAAI](https://doi.org/10.1609/aaai.v40i15.38261) | 2026-03 | [Project](https://github.com/yzkLearning/CO2IF) |
| [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) † | CVPR | 2026-03 | [Data](https://github.com/shreshthsaini/Beyond8Bits) |
| [**DLPFusion: Natural Language Prompted Infrared and Visible Image Fusion in Drone Scenarios**](https://openalex.org/works/W7130364508) | [Mobile Networks and Applications](https://doi.org/10.1007/s11036-026-02495-8) | 2026-02 | — |
| [**Tiled Prompts: Overcoming Prompt Misguidance in Image and Video Super-Resolution**](https://eccv.ecva.net/virtual/2026/poster/4355) | ECCV | 2026-02 | [Project](https://bryanswkim.github.io/tiled-prompts/) |
| [**QualiRAG: Retrieval-Augmented Generation for Visual Quality Understanding**](https://arxiv.org/abs/2601.18195) † | arXiv | 2026-01 | [Project](https://github.com/clh124/QualiRAG) |
| [**S3-CLIP: Video Super Resolution for Person-ReID**](https://arxiv.org/abs/2601.08807) | [WACVW](https://doi.org/10.1109/wacvw68408.2026.00174) | 2026-01 | [GitHub](https://github.com/TomasDelaney/S3-CLIP) |
| [**SCENE: Semantic-aware Codec Enhancement with Neural Embeddings**](https://arxiv.org/abs/2601.22189) | [ICASSP](https://doi.org/10.1109/ICASSP55912.2026.11460563) | 2026-01 | — |
| [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://arxiv.org/abs/2601.21915) † | [ACM MM](https://doi.org/10.1145/3767308.3838677) | 2026-01 | [Project](https://github.com/michaelliyunhao/VideoAesBench) |

**2025**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Lang3D-XL: Language Embedded 3D Gaussians for Large-scale Scenes**](https://arxiv.org/abs/2512.07807) † | [SIGGRAPH Asia](https://doi.org/10.1145/3757377.3763973) | 2025-12 | [GitHub](https://github.com/TAU-VAILab/Lang3D-XL)<br>![Stars](https://img.shields.io/github/stars/TAU-VAILab/Lang3D-XL.svg?style=social&label=Star) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://arxiv.org/abs/2512.06328) ‡ | [AAAI](https://doi.org/10.1609/aaai.v40i8.37544) | 2025-12 | — |
| [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) ‡ | arXiv | 2025-12 | [GitHub](https://github.com/Liuxinyv/ReViSE) |
| [**CLIPPan: Adapting CLIP as a Supervisor for Unsupervised Pansharpening**](https://arxiv.org/abs/2511.10896) | [AAAI](https://doi.org/10.1609/aaai.v40i7.37451) | 2025-11 | [GitHub](https://github.com/Jiabo-Liu/CLIPPan) |
| [**Prompt-Based Consistent Video Colorization**](https://arxiv.org/abs/2511.22330) | [ICIAP](https://doi.org/10.1007/978-3-032-10185-3_43) | 2025-11 | — |
| [**SRSplat: Feed-Forward Super-Resolution Gaussian Splatting from Sparse Multi-View Images**](https://arxiv.org/abs/2511.12040) | [AAAI](https://doi.org/10.1609/aaai.v40i6.42499) | 2025-11 | [GitHub](https://github.com/XinyuanHu66/SRSplat_Code) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) ‡ | arXiv | 2025-11 | — |
| [**Zero-Shot Video Deraining with Video Diffusion Models**](https://openaccess.thecvf.com/content/WACV2026/html/Varanka_Zero-Shot_Video_Deraining_with_Video_Diffusion_Models_WACV_2026_paper.html) | WACV | 2025-11 | [GitHub](https://github.com/tvaranka/ZSVD) |
| [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://arxiv.org/abs/2510.13084) ‡ | [PR](https://doi.org/10.1016/j.patcog.2026.115113) | 2025-10 | [GitHub](https://github.com/yiiizuo/Edit-Your-Interest) |
| [**MoA-VR: A Mixture-of-Agents System Toward All-in-One Video Restoration**](https://arxiv.org/abs/2510.08508) | [JSTSP](https://doi.org/10.1109/jstsp.2025.3627128) | 2025-10 | [Project](https://github.com/MediaX-SJTU/MoA-VR) |
| [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://arxiv.org/abs/2606.07024) ‡ | [IEEE Access](https://doi.org/10.1109/access.2025.3604810) | 2025-09 | [GitHub](https://github.com/mskimS2/GuideCAD) |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) ‡ | arXiv | 2025-08 | — |
| [**Multimodal Prior Learning with Double Constraint Alignment for Snapshot Spectral Compressive Imaging**](https://www.ijcai.org/proceedings/2025/263) | IJCAI | 2025-08 | — |
| [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) † | ICML | 2025-08 | [GitHub](https://github.com/xiao-mi-d/Q-CLIP) |
| [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) | NeurIPS | 2025-07 | [GitHub](https://github.com/taco-group/4KAgent) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) | WACV | 2025-07 | — |
| [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://arxiv.org/abs/2506.18564) † | [AAAI](https://doi.org/10.1609/aaai.v40i15.38285) | 2025-06 | [GitHub](https://github.com/xuanyuzhang21/VQ-Insight) |
| [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://arxiv.org/abs/2505.23010) | [TGRS](https://doi.org/10.1109/tgrs.2025.3612420) | 2025-05 | [GitHub](https://github.com/Mr-Bamboo/SeG-SR) |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://arxiv.org/abs/2504.11733) † | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3657415) | 2025-04 | — |
| [**TextSplat: Text-Guided Semantic Fusion for Generalizable Gaussian Splatting**](https://arxiv.org/abs/2504.09588) | [ACM MM](https://doi.org/10.1145/3746027.3755516) | 2025-04 | — |
| [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) | ICCV | 2025-03 | [GitHub](https://github.com/ZhehuiWu/MP-HSIR) |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://openalex.org/works/W4408223246) | [TCSVT](https://doi.org/10.1109/tcsvt.2025.3545795) | 2025-03 | — |
| [**Semantic-Aware Guidance for Blind Super-Resolution of Remote Sensing Images**](https://openalex.org/works/W4406856665) | [GRSL](https://doi.org/10.1109/lgrs.2025.3534824) | 2025-01 | — |

**2024 and earlier**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Leveraging Language-Aligned Visual Knowledge for Remote Sensing Image Spectral Super-Resolution**](https://openalex.org/works/W4407737730) | [WHISPERS](https://doi.org/10.1109/whispers65427.2024.10876515) | 2024-12 | [Project](https://github.com/Mr-Bamboo/LAVER) |
| [**Universal Video Face Restoration Method Based on Vision-Language Model**](https://proceedings.mlr.press/v260/xu25a.html) | ACML | 2024-12 | — |
| [**Enhancing Ultrahigh Resolution Remote Sensing Imagery Analysis With ImageRAG: A new framework**](https://arxiv.org/abs/2411.07688) † | [GRSM](https://doi.org/10.1109/mgrs.2025.3574742) | 2024-11 | [GitHub](https://github.com/om-ai-lab/ImageRAG) |
| [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://arxiv.org/abs/2411.15922) | [TGRS](https://doi.org/10.1109/tgrs.2026.3660506) | 2024-11 | [GitHub](https://github.com/chingheng0808/PromptHSI) |
| [**L-C4: Language-based video colorization for creative and consistent color**](https://arxiv.org/abs/2410.04972) | [Neurocomputing](https://doi.org/10.1016/j.neucom.2025.132199) | 2024-10 | — |
| [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) ‡ | NeurIPS | 2024-10 | [GitHub](https://github.com/SkyworkAI/Vitron) |
| [**Triplane-Smoothed Video Dehazing with CLIP-Enhanced Generalization**](https://openalex.org/works/W4401215246) | [IJCV](https://link.springer.com/article/10.1007/s11263-024-02161-0) | 2024-08 | — |
| [**LaSe-E2V: Towards Language-guided Semantic-aware Event-to-Video Reconstruction**](https://neurips.cc/virtual/2024/poster/96723) | NeurIPS | 2024-07 | [Project](https://vlislab22.github.io/LaSe-E2V/) |
| [**VP-LLM: Text-Driven 3D Volume Completion with Large Language Models through Patchification**](https://arxiv.org/abs/2406.05543) | arXiv | 2024-06 | — |
| [**CoCoCo: Improving Text-Guided Video Inpainting for Better Consistency, Controllability and Compatibility**](https://arxiv.org/abs/2403.12035) ‡ | [AAAI](https://doi.org/10.1609/aaai.v39i10.33203) | 2024-03 | [GitHub](https://github.com/zibojia/COCOCO) |
| [**GaussCtrl: Multi-View Consistent Text-Driven 3D Gaussian Splatting Editing**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2153_ECCV_2024_paper.php) ‡ | ECCV | 2024-03 | [GitHub](https://github.com/ActiveVisionLab/gaussctrl) |
| [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) ‡ | CVPR | 2024-01 | [GitHub](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| [**Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels**](https://proceedings.mlr.press/v235/wu24ah.html) † | ICML | 2023-12 | [GitHub](https://github.com/Q-Future/Q-Align) |
| [**Upscale-A-Video: Temporal-Consistent Diffusion Model for Real-World Video Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhou_Upscale-A-Video_Temporal-Consistent_Diffusion_Model_for_Real-World_Video_Super-Resolution_CVPR_2024_paper.html) | CVPR | 2023-12 | [GitHub](https://github.com/sczhou/Upscale-A-Video) |
| [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) | arXiv | 2023-11 | [GitHub](https://github.com/allenai/satlas-super-resolution) |
| [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://arxiv.org/abs/2307.11932) | [ICRA](https://doi.org/10.1109/icra57147.2024.10611694) | 2023-07 | [GitHub](https://github.com/submagr/RIC) |
| [**ColorDiffuser: Video Colorization with Pretrained Text-to-Image Diffusion Models**](https://arxiv.org/abs/2306.01732) | [ACM MM](https://doi.org/10.1145/3746027.3755761) | 2023-06 | [Project](https://colordiffuser.github.io/) |
| [**InNeRF360: Text-Guided 3D-Consistent Object Inpainting on 360-degree Neural Radiance Fields**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InNeRF360_Text-Guided_3D-Consistent_Object_Inpainting_on_360-degree_Neural_Radiance_Fields_CVPR_2024_paper.html) ‡ | CVPR | 2023-05 | [GitHub](https://github.com/IVRL/InNeRF360) |
| [**Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions**](https://openaccess.thecvf.com/content/ICCV2023/html/Haque_Instruct-NeRF2NeRF_Editing_3D_Scenes_with_Instructions_ICCV_2023_paper.html) ‡ | ICCV | 2023-03 | [GitHub](https://github.com/ayaanzhaque/instruct-nerf2nerf) |

[↑ Browse](#top)

<a id="resources"></a>

## 5 Data and Evaluation

[Dataset directory](#datasets) · [Datasets and data collection](#data-papers) · [Benchmarks and evaluation protocols](#benchmarks) · [Evaluation metrics and perception](#metrics)

<a id="datasets"></a>

### 5.1 Dataset directory

Counts refer to the indicated release. Paired counts give training and test sizes unless a validation set is shown.

| Task | Dataset | Size | Access | Notes |
|:--|:--|:--|:--|:--|
| SR | [DIV2K](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Agustsson_NTIRE_2017_Challenge_CVPR_2017_paper.html) | 800 / 100 / 100 | [Download](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | Images in the train, validation and test sets, respectively. |
| SR | [RealSR](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) | 459 / 100 | [GitHub](https://github.com/csjcai/RealSR) | RealSR v3 scenes captured at multiple focal lengths. |
| SR | [DRealSR](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/471_ECCV_2020_paper.php) | 2,507 pairs | [GitHub](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution) | Pairs at ×2, ×3 and ×4 in the original paper, including test splits. |
| LLIE | [LOLv1](https://daooshee.github.io/BMVC2018website/chen_bmvc18.pdf) | 485 / 15 | [Download](https://daooshee.github.io/BMVC2018website/) | Real paired low-light and normal-light images for training and testing. |
| LLIE | [MIT-Adobe FiveK](https://people.csail.mit.edu/sparis/publi/2011/cvpr_auto/Bychkovsky_11_Learning_Photo_Adjustment.pdf) | 5,000 originals | [Download](https://data.csail.mit.edu/graphics/fivek/) | Five expert retouches per photograph, for 25,000 edited outputs. |
| LLIE | [LOLv2](https://openalex.org/works/W3125869362) | 689 / 100 real, 900 / 100 synthetic | [GitHub](https://github.com/flyywh/SGM-Low-Light) | Training and test pairs by subset. |
| Dehaze | [RESIDE](https://arxiv.org/abs/1712.04143) | 13,990 ITS, 1,000 SOTS | [GitHub](https://github.com/Boyiliee/RESIDE-dataset-link) | Selected subsets only. ITS is indoor training data. SOTS contains indoor and outdoor tests. |
| Dehaze | [NH-Haze](https://openaccess.thecvf.com/content_CVPRW_2020/html/w31/Ancuti_NH-HAZE_An_Image_Dehazing_Benchmark_With_Non-Homogeneous_Hazy_and_Haze-Free_CVPRW_2020_paper.html) | 55 scenes | [Download](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) | Paired outdoor scenes with non-homogeneous haze. |
| Dehaze | [Haze-4K](https://arxiv.org/abs/2108.02934) | 3,000 / 1,000 | [GitHub](https://github.com/liuye123321/DMT-Net) | Synthetic hazy and clear image pairs with physical annotations. |
| Inpainting | [CelebA](https://openaccess.thecvf.com/content_iccv_2015/html/Liu_Deep_Learning_Face_ICCV_2015_paper.html) | 202,599 images | [Download](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | Face attributes and aligned face images. |
| Inpainting | [CelebA-HQ](https://iclr.cc/virtual/2018/poster/204) | 30,000 images | [Author scripts](https://github.com/tkarras/progressive_growing_of_gans) | High-resolution subset derived from CelebA. The author repository provides preparation scripts. |
| Inpainting, Derain | [MSCOCO](https://arxiv.org/abs/1405.0312) | ≈328k images | [Download](https://cocodataset.org/#download) | Approximate image count in the original COCO paper. Counts vary by release. |
| Derain | [Rain100H](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html) | 1,800 / 100 original | [Third-party index](https://github.com/MingTian99/Deraining_Studies/blob/master/DerainDatasets.md) | The later split has 200 test pairs. The linked third-party index distinguishes both versions. |
| Derain | [RainDrop](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html) | 861 training pairs | [GitHub](https://github.com/rui1996/DeRaindrop) | Real images with adherent droplets. Report the test subset separately when evaluating. |
| Deblur | [GoPro](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html) | 2,103 / 1,111 | [Download](https://seungjunnah.github.io/Datasets/gopro) | GOPRO Large training and test pairs synthesized from high-frame-rate video. |
| Deblur | [RealBlur](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/4924_ECCV_2020_paper.php) | 3,758 / 980 | [GitHub](https://github.com/rimchang/RealBlur) | RealBlur training and test pairs captured with different exposure times. |
| Deblur | [HIDE](https://openaccess.thecvf.com/content_ICCV_2019/html/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.html) | 6,397 / 2,025 | [GitHub](https://github.com/joanshen0508/HA_deblur) | Human-centered real-world motion blur pairs. |
| CT denoising | [LDCT-and-Projection-Data (TCIA)](https://pmc-oa-opendata.s3.amazonaws.com/PMC7985836.1/PMC7985836.1.txt) | 299 clinical exams | [Collection](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | Clinical CT images and projection data across head, chest and abdomen. TCIA lists phantom data separately. |
| CT denoising | [2016 AAPM Low Dose CT Grand Challenge](https://pmc-oa-opendata.s3.amazonaws.com/PMC5656004.1/PMC5656004.1.txt) | 10 / 20 cases | [Challenge](https://www.aapm.org/grandchallenge/lowdosect/) | 2016 challenge training and test cases. Slice counts depend on preprocessing. |
| CT denoising | [Mayo-2020 preprocessed](https://pmc-oa-opendata.s3.amazonaws.com/PMC7985836.1/PMC7985836.1.txt) | Derivative | [Third-party mirror](https://www.kaggle.com/datasets/tridibjyotidas/mayo-2020-preprocessed/data) | Third-party preprocessed release. The paper describes the parent collection. Check split provenance before use. |

[↑ Browse](#top)

<a id="data-papers"></a>

### 5.2 Datasets and data collection · 111

**2026**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) | arXiv | 2026-12 | — |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) | arXiv | 2026-11 | — |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) | arXiv | 2026-11 | — |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) | arXiv | 2026-10 | — |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) | arXiv | 2026-10 | — |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) | arXiv | 2026-10 | — |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) | arXiv | 2026-09 | — |
| [**An Evolutionary Agentic Approach for Open-ended Image Quality Perception**](https://arxiv.org/abs/2609.22942) | arXiv | 2026-09 | [Project](https://github.com/2kxx/PACE) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) | arXiv | 2026-09 | — |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) | arXiv | 2026-08 | [Project](https://github.com/YukeXing/3DGSI-Assessor) |
| [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) | AAAI 2027 (accepted) | 2026-08 | [GitHub](https://github.com/jyfu-vcl/CodecArena_public) |
| [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) | arXiv | 2026-08 | [GitHub](https://github.com/jzhws/LLaVA-Assessor) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) | arXiv | 2026-08 | — |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) | arXiv | 2026-07 | — |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://arxiv.org/abs/2607.16742) | [TCSVT](https://doi.org/10.1109/tcsvt.2026.3716410) | 2026-07 | — |
| [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://doi.org/10.1115/detc2026-193969) | ASME IDETC/CIE | 2026-07 | [GitHub](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://arxiv.org/abs/2606.07938) | [QoMEX](https://doi.org/10.1109/qomex69967.2026.11618383) | 2026-06 | [GitHub](https://github.com/swarna96/DAL-PCQA) |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) | NeurIPS | 2026-06 | [GitHub](https://github.com/nianbai006/SDG) |
| [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) | CVPRW | 2026-05 | [GitHub](https://github.com/yousranb/CT-DEGRADBENCH) |
| [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) | NeurIPS 2026 (author PDF) | 2026-05 | [GitHub](https://github.com/IntMeGroup/EditRefiner) |
| [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) | arXiv | 2026-05 | [GitHub](https://github.com/GeorgeMLP/sketch_edit) |
| [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) | NeurIPS | 2026-05 | [GitHub](https://github.com/Zhong-Chenchen/SenseBench) |
| [**DistortBench: Benchmarking Vision Language Models on Image Distortion Identification**](https://arxiv.org/abs/2604.19966) | ICML WS (EMM-QA) | 2026-04 | — |
| [**NTIRE 2026 The 3rd Restore Any Image Model (RAIM) Challenge: Professional Image Quality Assessment (Track 1)**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Qin_NTIRE_2026_The_3rd_Restore_Any_Image_Model_RAIM_Challenge_CVPRW_2026_paper.html) | CVPRW | 2026-04 | [GitHub](https://github.com/narthchin/RAIM-PIQA)<br>![Stars](https://img.shields.io/github/stars/narthchin/RAIM-PIQA.svg?style=social&label=Star) |
| [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) | arXiv | 2026-04 | [GitHub](https://github.com/wesar1/UniEditBench) |
| [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/ChonghuinanWang/CREval) |
| [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) | ECCV | 2026-03 | [GitHub](https://github.com/IntMeGroup/EditHF) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://arxiv.org/abs/2603.19775) | [Displays](https://doi.org/10.1016/j.displa.2026.103494) | 2026-03 | — |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) | arXiv | 2026-03 | — |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) | CVPR | 2026-03 | [Project](https://github.com/lizhuangzi/R4-CGQA) |
| [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) | CVPR | 2026-03 | [Data](https://github.com/shreshthsaini/Beyond8Bits) |
| [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) | CVPR | 2026-02 | [GitHub](https://github.com/FluoCLIP/FluoCLIP) |
| [**How Well Do Models Follow Visual Instructions? VIBE: A Systematic Benchmark for Visual Instruction-Driven Image Editing**](https://arxiv.org/abs/2602.01851) | arXiv | 2026-02 | [GitHub](https://github.com/hwanyu112/VIBE-Benchmark)<br>![Stars](https://img.shields.io/github/stars/hwanyu112/VIBE-Benchmark.svg?style=social&label=Star) |
| [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) | arXiv | 2026-02 | [GitHub](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) | arXiv | 2026-02 | — |
| [**Q-Bench-Portrait: Benchmarking Multimodal Large Language Models on Portrait Image Quality Perception**](https://arxiv.org/abs/2601.18346) | arXiv | 2026-01 | — |
| [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) | arXiv | 2026-01 | [GitHub](https://github.com/aba122/Q-Hawkeye) |
| [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://arxiv.org/abs/2601.21915) | [ACM MM](https://doi.org/10.1145/3767308.3838677) | 2026-01 | [Project](https://github.com/michaelliyunhao/VideoAesBench) |

**2025**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) | arXiv | 2025-12 | [GitHub](https://github.com/Liuxinyv/ReViSE) |
| [**DiffSeg30k: A Multi-Turn Diffusion Editing Benchmark for Localized AIGC Detection**](https://arxiv.org/abs/2511.19111) | arXiv | 2025-11 | [Data](https://huggingface.co/datasets/Chaos2629/Diffseg30k) |
| [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) | CVPR | 2025-11 | [GitHub](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://arxiv.org/abs/2511.13478) | [AAAI](https://doi.org/10.1609/aaai.v40i6.42464) | 2025-11 | [Project](https://github.com/adamhazimeh/SliDer) |
| [**Pico-Banana-400K: A Large-Scale Dataset for Text-Guided Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Qian_Pico-Banana-400K_A_Large-Scale_Dataset_for_Text-Guided_Image_Editing_CVPR_2026_paper.html) | CVPR | 2025-10 | [GitHub](https://github.com/apple-aiml-research/pico-banana-400k) |
| [**Unlocking Complex Image Editing via Natively Interleaved Visual Textual CoT with Deep Confidence Reasoning**](https://arxiv.org/abs/2510.08157) | [ECCV](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) | 2025-10 | [Project](https://github.com/zhentao-zou/MURE) |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) | arXiv | 2025-09 | — |
| [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/TIGER-AI-Lab/EditReward) |
| [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://arxiv.org/abs/2606.07024) | [IEEE Access](https://doi.org/10.1109/access.2025.3604810) | 2025-09 | [GitHub](https://github.com/mskimS2/GuideCAD) |
| [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://arxiv.org/abs/2508.14475) | [AAAI](https://doi.org/10.1609/aaai.v40i11.37846) | 2025-08 | [GitHub](https://github.com/sxfly99/FGResQ) |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://d-nb.info/1375409638/34) | [VisIntell](https://doi.org/10.1007/s44267-025-00083-0) | 2025-07 | [Project](https://github.com/wangzrk/DehazeMamba) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) | WACV | 2025-07 | — |
| [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) | CVPR | 2025-06 | [GitHub](https://github.com/alexlai2860/SnowMaster) |
| [**GIE-Bench: Towards Grounded Evaluation for Text-Guided Image Editing**](https://arxiv.org/abs/2505.11493) | arXiv | 2025-05 | [GitHub](https://github.com/apple-aiml-research/ml-gie-bench)<br>![Stars](https://img.shields.io/github/stars/apple-aiml-research/ml-gie-bench.svg?style=social&label=Star) |
| [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) | NeurIPS | 2025-05 | [GitHub](https://github.com/PKU-YuanGroup/ImgEdit) |

**2024 and earlier**

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**AnyEdit: Mastering Unified High-Quality Image Editing for Any Idea**](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_AnyEdit_Mastering_Unified_High-Quality_Image_Editing_for_Any_Idea_CVPR_2025_paper.html) | CVPR | 2024-11 | [GitHub](https://github.com/ZJU4EmbodiedAI/AnyEdit) |
| [**StoryTeller: Improving Long Video Description through Global Audio-Visual Character Identification**](https://arxiv.org/abs/2411.07076) | arXiv | 2024-11 | [GitHub](https://github.com/hyc2026/StoryTeller)<br>![Stars](https://img.shields.io/github/stars/hyc2026/StoryTeller.svg?style=social&label=Star) |
| [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://arxiv.org/abs/2410.16095) | [MMAsia](https://doi.org/10.1145/3696409.3700178) | 2024-10 | [GitHub](https://github.com/wangzrk/LMHaze) |
| [**Range-Null Latent Prior-guided Consistency Model for Low Light Image Enhancement**](https://lacuna.tiptreesystems.com/work/range-null-latent-prior-guided-consistency-model-for-low-light-image-enhancement/wrk_a64ac6a4847f7abacb71085e79b9afd7) | [OpenReview (withdrawn)](https://openreview.net/forum?id=Y8i3rF4Umc) | 2024-10 | — |
| [**Towards Injecting Medical Visual Knowledge into Multimodal LLMs at Scale**](https://aclanthology.org/2024.emnlp-main.418/) · HuatuoGPT-Vision | EMNLP | 2024-06 | [GitHub](https://github.com/FreedomIntelligence/HuatuoGPT-Vision)<br>![Stars](https://img.shields.io/github/stars/FreedomIntelligence/HuatuoGPT-Vision.svg?style=social&label=Star) |
| [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://arxiv.org/abs/2405.18842) | [TIP](https://doi.org/10.1109/tip.2025.3639998) | 2024-05 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) | CVPR | 2024-04 | [Data](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) | CVPR | 2024-01 | [GitHub](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) | ECCV | 2023-12 | [GitHub](https://github.com/XPixelGroup/DepictQA) |
| [**EmbodiedScan: A Holistic Multi-Modal 3D Perception Suite Towards Embodied AI**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_EmbodiedScan_A_Holistic_Multi-Modal_3D_Perception_Suite_Towards_Embodied_AI_CVPR_2024_paper.html) | CVPR | 2023-12 | [GitHub](https://github.com/Sage-PhysicalAI/EmbodiedScan)<br>![Stars](https://img.shields.io/github/stars/Sage-PhysicalAI/EmbodiedScan.svg?style=social&label=Star) |
| [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](https://arxiv.org/abs/2312.01771) | [TMLR](https://openreview.net/forum?id=qBTgnk2HAf) | 2023-12 | [GitHub](https://github.com/xvjiarui/IMProv) |
| [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) | arXiv | 2023-11 | [GitHub](https://github.com/allenai/satlas-super-resolution) |
| [**MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image Editing**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/64008fa30cba9b4d1ab1bd3bd3d57d61-Abstract-Datasets_and_Benchmarks.html) | NeurIPS | 2023-06 | [GitHub](https://github.com/OSU-NLP-Group/MagicBrush)<br>![Stars](https://img.shields.io/github/stars/OSU-NLP-Group/MagicBrush.svg?style=social&label=Star) |
| [**Segment Anything**](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html) | ICCV | 2023-04 | [GitHub](https://github.com/facebookresearch/segment-anything)<br>![Stars](https://img.shields.io/github/stars/facebookresearch/segment-anything.svg?style=social&label=Star) |
| [**ChatEdit: Towards multi-turn interactive facial image editing via dialogue**](https://aclanthology.org/2023.emnlp-main.899/) | EMNLP | 2023-03 | — |
| [**LAION-5B: An open large-scale dataset for training next generation image-text models**](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a1859debfb3b59d094f3504d5ebb6c25-Abstract-Datasets_and_Benchmarks.html) | NeurIPS | 2022-10 | [Data](https://laion.ai/blog/laion-5b/) |
| [**CelebV-HQ: A Large-Scale Video Facial Attributes Dataset**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/709_ECCV_2022_paper.php) | ECCV | 2022-07 | [GitHub](https://github.com/CelebV-HQ/CelebV-HQ)<br>![Stars](https://img.shields.io/github/stars/CelebV-HQ/CelebV-HQ.svg?style=social&label=Star) |
| [**Not Just Streaks: Towards Ground Truth for Single Image Deraining**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1506_ECCV_2022_paper.php) | ECCV | 2022-06 | [GitHub](https://github.com/UCLA-VMG/GT-RAIN)<br>![Stars](https://img.shields.io/github/stars/UCLA-VMG/GT-RAIN.svg?style=social&label=Star) |
| [**PIAFusion: A progressive infrared and visible image fusion network based on illumination aware**](https://openalex.org/works/W4220893768) | [Information Fusion](https://doi.org/10.1016/j.inffus.2022.03.007) | 2022-03 | [GitHub](https://github.com/Linfeng-Tang/PIAFusion) |
| [**Target-Aware Dual Adversarial Learning and a Multi-Scenario Multi-Modality Benchmark To Fuse Infrared and Visible for Object Detection**](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) | CVPR | 2022-03 | [GitHub](https://github.com/JinyuanLiu-CV/TarDAL) |
| [**From Synthetic to Real: Image Dehazing Collaborating with Unlabeled Real Data**](https://arxiv.org/abs/2108.02934) | [ACM MM](https://doi.org/10.1145/3474085.3475331) | 2021-08 | [GitHub](https://github.com/liuye123321/DMT-Net)<br>![Stars](https://img.shields.io/github/stars/liuye123321/DMT-Net.svg?style=social&label=Star) |
| [**Conceptual 12M: Pushing Web-Scale Image-Text Pre-Training To Recognize Long-Tail Visual Concepts**](https://openaccess.thecvf.com/content/CVPR2021/html/Changpinyo_Conceptual_12M_Pushing_Web-Scale_Image-Text_Pre-Training_To_Recognize_Long-Tail_Visual_CVPR_2021_paper.html) | CVPR | 2021-02 | [Data](https://github.com/google-research-datasets/conceptual-12m) |
| [**Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement**](https://openalex.org/works/W3125869362) | [TIP](https://doi.org/10.1109/tip.2021.3050850) | 2021-01 | [GitHub](https://github.com/flyywh/SGM-Low-Light)<br>![Stars](https://img.shields.io/github/stars/flyywh/SGM-Low-Light.svg?style=social&label=Star) |
| [**Low-dose CT image and projection dataset**](https://pmc-oa-opendata.s3.amazonaws.com/PMC7985836.1/PMC7985836.1.txt) | [Medical Physics](https://doi.org/10.1002/mp.14594) | 2020-11 | [Data](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) |
| [**Component Divide-and-Conquer for Real-World Image Super-Resolution**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/471_ECCV_2020_paper.php) | ECCV | 2020-08 | [GitHub](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution)<br>![Stars](https://img.shields.io/github/stars/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution.svg?style=social&label=Star) |
| [**Real-World Blur Dataset for Learning and Benchmarking Deblurring Algorithms**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/4924_ECCV_2020_paper.php) | ECCV | 2020-08 | [GitHub](https://github.com/rimchang/RealBlur)<br>![Stars](https://img.shields.io/github/stars/rimchang/RealBlur.svg?style=social&label=Star) |
| [**NH-HAZE: An Image Dehazing Benchmark with Non-Homogeneous Hazy and Haze-Free Images**](https://openaccess.thecvf.com/content_CVPRW_2020/html/w31/Ancuti_NH-HAZE_An_Image_Dehazing_Benchmark_With_Non-Homogeneous_Hazy_and_Haze-Free_CVPRW_2020_paper.html) | CVPRW | 2020-05 | [Data](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) |
| [**Real-MFF: A large realistic multi-focus image dataset with ground truth**](https://discovery.ucl.ac.uk/id/eprint/10106972/7/Xue_1-s2.0-S0167865520303007-main.pdf) | PRL | 2020-03 | [Data](https://github.com/Zancelot/Real-MFF) |
| [**Human-Aware Motion Deblurring**](https://openaccess.thecvf.com/content_ICCV_2019/html/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.html) | ICCV | 2019-10 | [Data](https://github.com/joanshen0508/HA_deblur) |
| [**LoDoPaB-CT, a benchmark dataset for low-dose computed tomography reconstruction**](https://www.nature.com/articles/s41597-021-00893-z) | Scientific Data | 2019-10 | [GitHub](https://github.com/jleuschn/lodopab_tech_ref) |
| [**Heavy Rain Image Restoration: Integrating Physics Model and Conditional Adversarial Learning**](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Heavy_Rain_Image_Restoration_Integrating_Physics_Model_and_Conditional_Adversarial_CVPR_2019_paper.html) | CVPR | 2019-04 | [GitHub](https://github.com/liruoteng/HeavyRainRemoval)<br>![Stars](https://img.shields.io/github/stars/liruoteng/HeavyRainRemoval.svg?style=social&label=Star) |
| [**Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model**](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) | ICCV | 2019-04 | [GitHub](https://github.com/csjcai/RealSR)<br>![Stars](https://img.shields.io/github/stars/csjcai/RealSR.svg?style=social&label=Star) |
| [**Deep Retinex Decomposition for Low-Light Enhancement**](https://daooshee.github.io/BMVC2018website/chen_bmvc18.pdf) | BMVC | 2018-08 | [GitHub](https://github.com/weichen582/RetinexNet)<br>![Stars](https://img.shields.io/github/stars/weichen582/RetinexNet.svg?style=social&label=Star) |
| [**Conceptual Captions: A Cleaned, Hypernymed, Image Alt-text Dataset For Automatic Image Captioning**](https://aclanthology.org/P18-1238/) | ACL | 2018-07 | [Data](https://github.com/google-research-datasets/conceptual-captions) |
| [**A High-Quality Denoising Dataset for Smartphone Cameras**](https://openaccess.thecvf.com/content_cvpr_2018/html/Abdelhamed_A_High-Quality_Denoising_CVPR_2018_paper.html) | CVPR | 2018-06 | [GitHub](https://github.com/AbdoKamel/sidd-ground-truth-image-estimation)<br>![Stars](https://img.shields.io/github/stars/AbdoKamel/sidd-ground-truth-image-estimation.svg?style=social&label=Star) |
| [**Real-world Noisy Image Denoising: A New Benchmark**](https://arxiv.org/abs/1804.02603) | arXiv | 2018-04 | [GitHub](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset)<br>![Stars](https://img.shields.io/github/stars/csjunxu/PolyU-Real-World-Noisy-Images-Dataset.svg?style=social&label=Star) |
| [**The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**](https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html) | CVPR | 2018-01 | [GitHub](https://github.com/richzhang/PerceptualSimilarity)<br>![Stars](https://img.shields.io/github/stars/richzhang/PerceptualSimilarity.svg?style=social&label=Star) |
| [**Benchmarking Single-Image Dehazing and Beyond**](https://arxiv.org/abs/1712.04143) | [TIP](https://doi.org/10.1109/TIP.2018.2867951) | 2017-12 | [Data](https://github.com/Boyiliee/RESIDE-dataset-link) |
| [**Attentive Generative Adversarial Network for Raindrop Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html) | CVPR | 2017-11 | [GitHub](https://github.com/rui1996/DeRaindrop)<br>![Stars](https://img.shields.io/github/stars/rui1996/DeRaindrop.svg?style=social&label=Star) |
| [**Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge**](https://pmc-oa-opendata.s3.amazonaws.com/PMC5656004.1/PMC5656004.1.txt) | [Medical Physics](https://doi.org/10.1002/mp.12345) | 2017-10 | [Data](https://www.aapm.org/grandchallenge/lowdosect/) |
| [**Progressive Growing of GANs for Improved Quality, Stability, and Variation**](https://iclr.cc/virtual/2018/poster/204) | ICLR | 2017-10 | [GitHub](https://github.com/tkarras/progressive_growing_of_gans)<br>![Stars](https://img.shields.io/github/stars/tkarras/progressive_growing_of_gans.svg?style=social&label=Star) |
| [**DesnowNet: Context-Aware Deep Network for Snow Removal**](https://arxiv.org/abs/1708.04512) | [TIP](https://doi.org/10.1109/TIP.2018.2806202) | 2017-08 | [Project](https://sites.google.com/view/yunfuliu/desnownet) |
| [**Benchmarking Denoising Algorithms With Real Photographs**](https://openaccess.thecvf.com/content_cvpr_2017/html/Plotz_Benchmarking_Denoising_Algorithms_CVPR_2017_paper.html) | CVPR | 2017-07 | [Data](https://noise.visinf.tu-darmstadt.de/) |
| [**NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study**](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Agustsson_NTIRE_2017_Challenge_CVPR_2017_paper.html) | CVPRW | 2017-07 | [Data](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| [**Image De-Raining Using a Conditional Generative Adversarial Network**](https://arxiv.org/abs/1701.05957) | [TCSVT](https://doi.org/10.1109/tcsvt.2019.2920407) | 2017-01 | [GitHub](https://github.com/hezhangsprinter/ID-CGAN)<br>![Stars](https://img.shields.io/github/stars/hezhangsprinter/ID-CGAN.svg?style=social&label=Star) |
| [**Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring**](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html) | CVPR | 2016-12 | [GitHub](https://github.com/SeungjunNah/DeepDeblur_release)<br>![Stars](https://img.shields.io/github/stars/SeungjunNah/DeepDeblur_release.svg?style=social&label=Star) |
| [**LIME: Low-Light Image Enhancement via Illumination Map Estimation**](https://openalex.org/works/W2566376500) | [TIP](https://doi.org/10.1109/TIP.2016.2639450) | 2016-12 | [Project](https://sites.google.com/view/xjguo/lime) |
| [**Deep Joint Rain Detection and Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html) | CVPR | 2016-09 | [GitHub](https://github.com/ZhangXinNan/RainDetectionAndRemoval)<br>![Stars](https://img.shields.io/github/stars/ZhangXinNan/RainDetectionAndRemoval.svg?style=social&label=Star) |
| [**A Holistic Approach to Cross-Channel Image Noise Modeling and Its Application to Image Denoising**](https://openaccess.thecvf.com/content_cvpr_2016/html/Nam_A_Holistic_Approach_CVPR_2016_paper.html) | CVPR | 2016-06 | [GitHub](https://github.com/woozzu/ccnoise)<br>![Stars](https://img.shields.io/github/stars/woozzu/ccnoise.svg?style=social&label=Star) |
| [**Single Image Super-Resolution From Transformed Self-Exemplars**](https://openaccess.thecvf.com/content_cvpr_2015/html/Huang_Single_Image_Super-Resolution_2015_CVPR_paper.html) | CVPR | 2015-06 | [GitHub](https://github.com/jbhuang0604/SelfExSR)<br>![Stars](https://img.shields.io/github/stars/jbhuang0604/SelfExSR.svg?style=social&label=Star) |
| [**Microsoft COCO Captions: Data Collection and Evaluation Server**](https://arxiv.org/abs/1504.00325) | arXiv | 2015-04 | [GitHub](https://github.com/tylin/coco-caption)<br>![Stars](https://img.shields.io/github/stars/tylin/coco-caption.svg?style=social&label=Star) |
| [**Deep Learning Face Attributes in the Wild**](https://openaccess.thecvf.com/content_iccv_2015/html/Liu_Deep_Learning_Face_ICCV_2015_paper.html) | ICCV | 2014-11 | [Data](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| [**Microsoft COCO: Common Objects in Context**](https://arxiv.org/abs/1405.0312) | [ECCV](https://doi.org/10.1007/978-3-319-10602-1_48) | 2014-05 | [GitHub](https://github.com/cocodataset/cocoapi)<br>![Stars](https://img.shields.io/github/stars/cocodataset/cocoapi.svg?style=social&label=Star) |
| [**Im2Text: Describing Images Using 1 Million Captioned Photographs**](https://proceedings.neurips.cc/paper_files/paper/2011/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html) | NeurIPS | 2011-12 | [Data](https://www.cs.rice.edu/~vo9/sbucaptions/) |
| [**Learning Photographic Global Tonal Adjustment with a Database of Input/Output Image Pairs**](https://people.csail.mit.edu/sparis/publi/2011/cvpr_auto/Bychkovsky_11_Learning_Photo_Adjustment.pdf) | [CVPR](https://doi.org/10.1109/CVPR.2011.5995413) | 2011-06 | [Data](https://data.csail.mit.edu/graphics/fivek/) |
| [**A Statistical Evaluation of Recent Full Reference Image Quality Assessment Algorithms**](https://utw10503.utweb.utexas.edu/publications/2006/hrs-transIP-06.pdf) | TIP | 2006-10 | [Data](https://live.ece.utexas.edu/research/quality/subjective.htm) |
| [**A Database of Human Segmented Natural Images and its Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics**](https://vision.ics.uci.edu/papers/a-database-of-human-segmented-natural-images-and-2001/) | ICCV | 2001-07 | [Data](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) |

[↑ Browse](#top)

<a id="benchmarks"></a>

### 5.3 Benchmarks and evaluation protocols · 50

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) | arXiv | 2026-11 | — |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) | arXiv | 2026-10 | — |
| [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) | arXiv | 2026-10 | [GitHub](https://github.com/vivo/BluePixel) |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) | arXiv | 2026-10 | — |
| [**Geometric Similarity in VLM Low-Level Vision Representations**](https://arxiv.org/abs/2610.00848) | arXiv | 2026-10 | — |
| [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) | arXiv | 2026-10 | [GitHub](https://github.com/dhryougit/Hallucination-Assessment) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) | arXiv | 2026-09 | — |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://arxiv.org/abs/2609.24768) | [ACM MM](https://doi.org/10.1145/3767308.3835726) | 2026-09 | — |
| [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) | AAAI 2027 (accepted) | 2026-08 | [GitHub](https://github.com/jyfu-vcl/CodecArena_public) |
| [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) | arXiv | 2026-07 | [GitHub](https://github.com/drdecurto/LLMforge) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) | EMNLP | 2026-06 | — |
| [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) | NeurIPS | 2026-06 | [Project](https://github.com/MediaX-SJTU/LL-Bench) |
| [**Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation**](https://arxiv.org/abs/2606.02002) | arXiv | 2026-06 | — |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) | arXiv | 2026-06 | — |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) | arXiv | 2026-06 | — |
| [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) | CVPRW | 2026-05 | [GitHub](https://github.com/yousranb/CT-DEGRADBENCH) |
| [**Employing Vision-Language Models for Face Image Quality Assessment**](https://arxiv.org/abs/2605.17489) | [FG](https://doi.org/10.1109/fg67764.2026.11557013) | 2026-05 | [GitHub](https://github.com/ThEnded32/VLM4FIQA) |
| [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) | NeurIPS | 2026-05 | [GitHub](https://github.com/Zhong-Chenchen/SenseBench) |
| [**DistortBench: Benchmarking Vision Language Models on Image Distortion Identification**](https://arxiv.org/abs/2604.19966) | ICML WS (EMM-QA) | 2026-04 | — |
| [**EvaNet: Toward More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://arxiv.org/abs/2604.02896) | [TPAMI](https://doi.org/10.1109/tpami.2026.3681958) | 2026-04 | [Project](https://github.com/AWCXV/EvaNet) |
| [**NTIRE 2026 The 3rd Restore Any Image Model (RAIM) Challenge: Professional Image Quality Assessment (Track 1)**](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Qin_NTIRE_2026_The_3rd_Restore_Any_Image_Model_RAIM_Challenge_CVPRW_2026_paper.html) | CVPRW | 2026-04 | [GitHub](https://github.com/narthchin/RAIM-PIQA) |
| [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) | arXiv | 2026-04 | [GitHub](https://github.com/wesar1/UniEditBench) |
| [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/ChonghuinanWang/CREval) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://arxiv.org/abs/2603.19775) | [Displays](https://doi.org/10.1016/j.displa.2026.103494) | 2026-03 | — |
| [**Image Quality Assessment of Vision-language Models using Psychophysical Data**](https://arxiv.org/abs/2603.24578) | [CIC](https://imaging.org/IST/Conferences/CIC/CIC2026/CIC34_Program.aspx?WebsiteKey=6d978a6f-475d-46cc-bcf2-7a9e3d5f8f82) | 2026-03 | — |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) | arXiv | 2026-03 | — |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) | CVPR | 2026-03 | [Project](https://github.com/lizhuangzi/R4-CGQA) |
| [**How Well Do Models Follow Visual Instructions? VIBE: A Systematic Benchmark for Visual Instruction-Driven Image Editing**](https://arxiv.org/abs/2602.01851) | arXiv | 2026-02 | [GitHub](https://github.com/hwanyu112/VIBE-Benchmark) |
| [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) | arXiv | 2026-02 | [GitHub](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge) |
| [**MCIE: Multimodal LLM-Driven Complex Instruction Image Editing with Spatial Guidance**](https://arxiv.org/abs/2602.07993) | [AAAI](https://doi.org/10.1609/aaai.v40i4.37225) | 2026-02 | — |
| [**Q-Bench-Portrait: Benchmarking Multimodal Large Language Models on Portrait Image Quality Perception**](https://arxiv.org/abs/2601.18346) | arXiv | 2026-01 | — |
| [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://arxiv.org/abs/2601.21915) | [ACM MM](https://doi.org/10.1145/3767308.3838677) | 2026-01 | [Project](https://github.com/michaelliyunhao/VideoAesBench) |
| [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) | arXiv | 2025-12 | [GitHub](https://github.com/Liuxinyv/ReViSE) |
| [**DiffSeg30k: A Multi-Turn Diffusion Editing Benchmark for Localized AIGC Detection**](https://arxiv.org/abs/2511.19111) | arXiv | 2025-11 | [Data](https://huggingface.co/datasets/Chaos2629/Diffseg30k) |
| [**From Filters to VLMs: Benchmarking Defogging Methods through Object Detection and Segmentation Performance**](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/html/Aryashad_From_Filters_to_VLMs_Benchmarking_Defogging_Methods_through_Object_Detection_WACVW_2026_paper.html) | WACVW | 2025-10 | [GitHub](https://github.com/prazmara/defog-detection-benchmark)<br>![Stars](https://img.shields.io/github/stars/prazmara/defog-detection-benchmark.svg?style=social&label=Star) |
| [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) | arXiv | 2025-10 | [GitHub](https://github.com/HerzogFL/VisPainter) |
| [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/TianyuCodings/EdiVal) |
| [**Evaluating Robustness of Vision-Language Models Under Noisy Conditions**](https://arxiv.org/abs/2509.12492) | [CCWC](https://doi.org/10.1109/ccwc67433.2026.11393772) | 2025-09 | — |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) | arXiv | 2025-08 | — |
| [**GIE-Bench: Towards Grounded Evaluation for Text-Guided Image Editing**](https://arxiv.org/abs/2505.11493) | arXiv | 2025-05 | [GitHub](https://github.com/apple-aiml-research/ml-gie-bench) |
| [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) | NeurIPS | 2025-05 | [GitHub](https://github.com/PKU-YuanGroup/ImgEdit) |
| [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) | ICCV | 2025-05 | [GitHub](https://github.com/aimagelab/DICE) |
| [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://arxiv.org/abs/2411.09449) | [AAAI](https://doi.org/10.1609/aaai.v39i6.32651) | 2024-11 | [GitHub](https://github.com/speedster01mct/Image-Regeneration) |
| [**Vision Language Models Are Blind: Failing to Translate Detailed Visual Features into Words**](https://www.nature.com/articles/s44488-026-00020-0) | Communications AI &amp; Computing | 2024-07 | [GitHub](https://github.com/anguyen8/vision-llms-are-blind)<br>![Stars](https://img.shields.io/github/stars/anguyen8/vision-llms-are-blind.svg?style=social&label=Star) |
| [**EmbodiedScan: A Holistic Multi-Modal 3D Perception Suite Towards Embodied AI**](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_EmbodiedScan_A_Holistic_Multi-Modal_3D_Perception_Suite_Towards_Embodied_AI_CVPR_2024_paper.html) | CVPR | 2023-12 | [GitHub](https://github.com/Sage-PhysicalAI/EmbodiedScan) |
| [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) | CVPR | 2023-08 | [GitHub](https://github.com/JIA-Lab-research/LISA) |
| [**Real-World Blur Dataset for Learning and Benchmarking Deblurring Algorithms**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/4924_ECCV_2020_paper.php) | ECCV | 2020-08 | [GitHub](https://github.com/rimchang/RealBlur) |
| [**Real-world Noisy Image Denoising: A New Benchmark**](https://arxiv.org/abs/1804.02603) | arXiv | 2018-04 | [GitHub](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset) |
| [**Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge**](https://pmc-oa-opendata.s3.amazonaws.com/PMC5656004.1/PMC5656004.1.txt) | [Medical Physics](https://doi.org/10.1002/mp.12345) | 2017-10 | [Data](https://www.aapm.org/grandchallenge/lowdosect/) |
| [**Benchmarking Denoising Algorithms With Real Photographs**](https://openaccess.thecvf.com/content_cvpr_2017/html/Plotz_Benchmarking_Denoising_Algorithms_CVPR_2017_paper.html) | CVPR | 2017-07 | [Data](https://noise.visinf.tu-darmstadt.de/) |

[↑ Browse](#top)

<a id="metrics"></a>

### 5.4 Evaluation metrics and perception · 12

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) | EMNLP | 2026-06 | — |
| [**Rethinking Cross-Domain Evaluation for Face Forgery Detection with Semantic Fine-grained Alignment and Mixture-of-Experts**](https://arxiv.org/abs/2604.21478) | arXiv | 2026-04 | [GitHub](https://github.com/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts)<br>![Stars](https://img.shields.io/github/stars/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts.svg?style=social&label=Star) |
| [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) | arXiv | 2023-11 | [GitHub](https://github.com/allenai/satlas-super-resolution) |
| [**MANIQA: Multi-Dimension Attention Network for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/html/Yang_MANIQA_Multi-Dimension_Attention_Network_for_No-Reference_Image_Quality_Assessment_CVPRW_2022_paper.html) | CVPRW | 2022-04 | [GitHub](https://github.com/IIGROUP/MANIQA)<br>![Stars](https://img.shields.io/github/stars/IIGROUP/MANIQA.svg?style=social&label=Star) |
| [**MUSIQ: Multi-Scale Image Quality Transformer**](https://openaccess.thecvf.com/content/ICCV2021/html/Ke_MUSIQ_Multi-Scale_Image_Quality_Transformer_ICCV_2021_paper.html) | ICCV | 2021-08 | [GitHub](https://github.com/google-research/google-research/tree/master/musiq) |
| [**Effectively Unbiased FID and Inception Score and Where to Find Them**](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.html) | CVPR | 2019-11 | [GitHub](https://github.com/mchong6/FID_IS_infinity)<br>![Stars](https://img.shields.io/github/stars/mchong6/FID_IS_infinity.svg?style=social&label=Star) |
| [**The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**](https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html) | CVPR | 2018-01 | [GitHub](https://github.com/richzhang/PerceptualSimilarity) |
| [**The Perception-Distortion Tradeoff**](https://openaccess.thecvf.com/content_cvpr_2018/html/Blau_The_Perception-Distortion_Tradeoff_CVPR_2018_paper.html) | CVPR | 2017-11 | [Project](https://webee.technion.ac.il/people/tomermic/PerceptionDistortion/PD_tradeoff.htm) |
| [**GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium**](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html) | NeurIPS | 2017-06 | [GitHub](https://github.com/bioinf-jku/TTUR)<br>![Stars](https://img.shields.io/github/stars/bioinf-jku/TTUR.svg?style=social&label=Star) |
| [**Making a “Completely Blind” Image Quality Analyzer**](https://www.colorado.edu/lab/live/publications/mittal2013.pdf) | [SPL](https://doi.org/10.1109/LSP.2012.2227726) | 2012-11 | [Project](https://live.ece.utexas.edu/research/quality/niqe_release.zip) |
| [**A Statistical Evaluation of Recent Full Reference Image Quality Assessment Algorithms**](https://utw10503.utweb.utexas.edu/publications/2006/hrs-transIP-06.pdf) | TIP | 2006-10 | [Data](https://live.ece.utexas.edu/research/quality/subjective.htm) |
| [**Image Quality Assessment: From Error Visibility to Structural Similarity**](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) | TIP | 2004-04 | [Project](https://ece.uwaterloo.ca/~z70wang/research/ssim/) |

[↑ Browse](#top)

<a id="reading"></a>

## 6 Further Reading

[Surveys and reviews](#surveys) · [Foundations and general-purpose models](#foundations) · [Restoration and vision baselines](#baselines) · [Related extensions](#extensions) · [Other related work](#other)

<a id="surveys"></a>

### 6.1 Surveys and reviews · 24

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Semantic and Multimodal Approaches to Content Restoration: An Image-Centered Review**](https://www.mdpi.com/1424-8220/26/22/7344) | Sensors | 2026-11 | — |
| [**Vision–Language Models in Ultrasound Imaging: A Comprehensive Review**](https://www.mdpi.com/2313-433x/12/10/493) | Journal of Imaging | 2026-10 | — |
| [**Medical Vision-Language Models: Existing Technologies, Clinical Applications and Future Directions**](https://www.mdpi.com/1424-8220/26/13/3998) | Sensors | 2026-06 | — |
| [**The New Frontier of Quality Evaluation for Visual Sensors: A Survey of Large Multimodal Model-Based Methods**](https://www.mdpi.com/1424-8220/26/8/2530) | Sensors | 2026-04 | — |
| [**Language-Driven Image Restoration and Semantic-Aware Quality Assessment: A Survey**](https://sciety.org/articles/activity/10.20944/preprints202603.2366.v2) | [Preprints.org](https://www.preprints.org/manuscript/202603.2366/v2) | 2026-03 | [Project](https://github.com/MingyuLiu1/Language-Driven-IR-and-IQA) |
| [**Vision Encoders in Vision-Language Models: A Survey**](https://jina.ai/pdf/vision-encoder-survey.pdf) | Tech Report | 2025-12 | — |
| [**10 Open Challenges Steering the Future of Vision-Language-Action Models**](https://arxiv.org/abs/2511.05936) | [AAAI](https://doi.org/10.1609/aaai.v40i46.41333) | 2025-11 | — |
| [**Clear Roads, Clear Vision: Advancements in Multi-Weather Restoration for Smart Transportation**](https://arxiv.org/abs/2510.09228) | [TITS](https://doi.org/10.1109/tits.2026.3681601) | 2025-10 | [Project](https://github.com/ChaudharyUPES/A-comprehensive-review-on-Multi-weather-restoration) |
| [**Vision Language Models: A Survey of 26K Papers**](https://arxiv.org/abs/2510.09586) | arXiv | 2025-10 | — |
| [**A comprehensive survey of Vision–Language Models: Pretrained models, fine-tuning, prompt engineering, adapters, and benchmark datasets**](https://minhdl93.github.io/public/papers/if_25.pdf) | [Information Fusion](https://doi.org/10.1016/j.inffus.2025.103623) | 2025-08 | [Project](https://github.com/SufyanDanish/VLM-Survey-) |
| [**A Survey of State of the Art Large Vision Language Models: Alignment, Benchmark, Evaluations and Challenges**](https://arxiv.org/abs/2501.02189) | [CVPRW](https://doi.org/10.1109/cvprw67362.2025.00147) | 2025-01 | [GitHub](https://github.com/zli12321/Vision-Language-Models-Overview)<br>![Stars](https://img.shields.io/github/stars/zli12321/Vision-Language-Models-Overview.svg?style=social&label=Star) |
| [**Instruction-Guided Editing Controls for Images and Multimedia: A Survey in LLM era**](https://arxiv.org/abs/2411.09955) | arXiv | 2024-11 | [Data](https://github.com/tamlhp/awesome-instructional-editing) |
| [**A Survey on All-in-One Image Restoration: Taxonomy, Evaluation and Future Trends**](https://arxiv.org/abs/2410.15067) | [TPAMI](https://doi.org/10.1109/tpami.2025.3598132) | 2024-10 | [GitHub](https://github.com/Harbinzzy/All-in-One-Image-Restoration-Survey)<br>![Stars](https://img.shields.io/github/stars/Harbinzzy/All-in-One-Image-Restoration-Survey.svg?style=social&label=Star) |
| [**Diffusion Models in Low-Level Vision: A Survey**](https://arxiv.org/abs/2406.11138) | [TPAMI](https://doi.org/10.1109/tpami.2025.3545047) | 2024-06 | [Project](https://github.com/ChunmingHe/awesome-diffusion-models-in-low-level-vision) |
| [**Exploring the Frontier of Vision-Language Models: A Survey of Current Methodologies and Future Directions**](https://arxiv.org/abs/2404.07214) | arXiv | 2024-02 | — |
| [**Data efficient deep learning for medical image analysis: A survey**](https://arxiv.org/abs/2310.06557) | arXiv | 2023-10 | — |
| [**A Survey on Multimodal Large Language Models**](https://doi.org/10.1093/nsr/nwae403) | NSR | 2023-06 | [Project](https://github.com/MiG-NJU/Awesome-Multimodal-Large-Language-Models) |
| [**Vision-Language Models for Vision Tasks: A Survey**](https://arxiv.org/abs/2304.00685) | [TPAMI](https://doi.org/10.1109/tpami.2024.3369699) | 2023-04 | [Project](https://github.com/jingyi0000/VLM_survey) |
| [**Low-Light Image Enhancement: A Comparative Review and Prospects**](https://openalex.org/works/W4290713858) | [IEEE Access](https://doi.org/10.1109/ACCESS.2022.3197629) | 2022-08 | — |
| [**A Comprehensive Survey and Taxonomy on Single Image Dehazing Based on Deep Learning**](https://arxiv.org/abs/2106.03323) | [ACM CSUR](https://doi.org/10.1145/3576918) | 2021-06 | [Project](https://github.com/Xiaofeng-life/AwesomeDehazing) |
| [**A Survey of Embodied AI: From Simulators to Research Tasks**](https://arxiv.org/abs/2103.04918) | [TETCI](https://doi.org/10.1109/TETCI.2022.3141105) | 2021-03 | — |
| [**A Comprehensive Survey of Neural Architecture Search: Challenges and Solutions**](https://www.xiaojun.ai/papers/NAS-Survey.pdf) | ACM CSUR | 2020-06 | [Project](https://github.com/pzhren/Awesome-NAS) |
| [**Deep Audio-visual Learning: A Survey**](https://arxiv.org/abs/2001.04758) | [IJAC](https://doi.org/10.1007/s11633-021-1293-0) | 2020-01 | — |
| [**Brief review of image denoising techniques**](https://openalex.org/works/W2956015785) | [Vis. Comput. Ind. Biomed. Art](https://doi.org/10.1186/s42492-019-0016-7) | 2019-07 | — |

[↑ Browse](#top)

<a id="foundations"></a>

### 6.2 Foundations and general-purpose models · 50

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Generator-Assistant Stepwise Rollback Framework for Large Language Model Agent**](https://doi.org/10.18653/v1/2025.emnlp-main.892) | EMNLP | 2025-03 | [GitHub](https://github.com/wisper12933/GA-Rollback)<br>![Stars](https://img.shields.io/github/stars/wisper12933/GA-Rollback.svg?style=social&label=Star) |
| [**On Domain-Adaptive Post-Training for Multimodal Large Language Models**](https://doi.org/10.18653/v1/2025.findings-emnlp.17) | EMNLP Findings | 2024-11 | [GitHub](https://github.com/bigai-ai/QA-Synthesizer)<br>![Stars](https://img.shields.io/github/stars/bigai-ai/QA-Synthesizer.svg?style=social&label=Star) |
| [**GPT-4o System Card**](https://cdn.openai.com/gpt-4o-system-card.pdf) | OpenAI | 2024-08 | — |
| [**Lumina-mGPT: Flexible Photorealistic Autoregressive Text-to-Image Generation**](https://arxiv.org/abs/2408.02657) | [IJCV](https://doi.org/10.1007/s11263-026-02795-2) | 2024-08 | [GitHub](https://github.com/Alpha-VLLM/Lumina-mGPT)<br>![Stars](https://img.shields.io/github/stars/Alpha-VLLM/Lumina-mGPT.svg?style=social&label=Star) |
| [**MLeVLM: Improve Multi-level Progressive Capabilities based on Multimodal Large Language Model for Medical Visual Question Answering**](https://aclanthology.org/2024.findings-acl.296/) | ACL Findings | 2024-08 | [Project](https://github.com/yanyuanOO/MLeVLM) |
| [**MiniGPT-Med: A Unified Vision-Language Model for Radiology Image Understanding**](https://arxiv.org/abs/2407.04106) | [TMLR](https://openreview.net/forum?id=NenHFEg1Di) | 2024-07 | [GitHub](https://github.com/Vision-CAIR/MiniGPT-Med) |
| [**Towards Injecting Medical Visual Knowledge into Multimodal LLMs at Scale**](https://aclanthology.org/2024.emnlp-main.418/) · HuatuoGPT-Vision | EMNLP | 2024-06 | [GitHub](https://github.com/FreedomIntelligence/HuatuoGPT-Vision) |
| [**MMCTAgent: Multi-modal Critical Thinking Agent Framework for Complex Visual Reasoning**](https://www.microsoft.com/en-us/research/publication/mmctagent-multi-modal-critical-thinking-agent-framework-for-complex-visual-reasoning/) | NeurIPSW | 2024-05 | [GitHub](https://github.com/microsoft/MMCTAgent)<br>![Stars](https://img.shields.io/github/stars/microsoft/MMCTAgent.svg?style=social&label=Star) |
| [**CoLLaVO: Crayon Large Language and Vision mOdel**](https://doi.org/10.18653/v1/2024.findings-acl.66) | ACL Findings | 2024-02 | [GitHub](https://github.com/ByungKwanLee/CoLLaVO)<br>![Stars](https://img.shields.io/github/stars/ByungKwanLee/CoLLaVO.svg?style=social&label=Star) |
| [**DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**](https://arxiv.org/abs/2402.03300) | arXiv | 2024-02 | [GitHub](https://github.com/deepseek-ai/DeepSeek-Math)<br>![Stars](https://img.shields.io/github/stars/deepseek-ai/DeepSeek-Math.svg?style=social&label=Star) |
| [**LLaVA-NeXT: Improved reasoning, OCR, and world knowledge**](https://llava-vl.github.io/blog/2024-01-30-llava-next/) | Blog | 2024-01 | [GitHub](https://github.com/haotian-liu/LLaVA) |
| [**Gemini: A Family of Highly Capable Multimodal Models**](https://arxiv.org/abs/2312.11805) | arXiv | 2023-12 | [Project](https://blog.google/technology/ai/google-gemini-ai/) |
| [**Chat-UniVi: Unified Visual Representation Empowers Large Language Models with Image and Video Understanding**](https://openaccess.thecvf.com/content/CVPR2024/html/Jin_Chat-UniVi_Unified_Visual_Representation_Empowers_Large_Language_Models_with_Image_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/PKU-YuanGroup/Chat-UniVi)<br>![Stars](https://img.shields.io/github/stars/PKU-YuanGroup/Chat-UniVi.svg?style=social&label=Star) |
| [**CogVLM: Visual Expert for Pretrained Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dc06d4d2792265fb5454a6092bfd5c6a-Abstract-Conference.html) | NeurIPS | 2023-11 | [GitHub](https://github.com/zai-org/CogVLM)<br>![Stars](https://img.shields.io/github/stars/zai-org/CogVLM.svg?style=social&label=Star) |
| [**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**](https://openaccess.thecvf.com/content/CVPR2024/html/Xiao_Florence-2_Advancing_a_Unified_Representation_for_a_Variety_of_Vision_CVPR_2024_paper.html) | CVPR | 2023-11 | [Weights](https://huggingface.co/microsoft/Florence-2-large) |
| [**mPLUG-Owl2: Revolutionizing Multi-modal Large Language Model with Modality Collaboration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ye_mPLUG-Owl2_Revolutionizing_Multi-modal_Large_Language_Model_with_Modality_Collaboration_CVPR_2024_paper.html) | CVPR | 2023-11 | [GitHub](https://github.com/X-PLUG/mPLUG-Owl)<br>![Stars](https://img.shields.io/github/stars/X-PLUG/mPLUG-Owl.svg?style=social&label=Star) |
| [**Improved Baselines with Visual Instruction Tuning**](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html) | CVPR | 2023-10 | [GitHub](https://github.com/haotian-liu/LLaVA) |
| [**Mistral 7B**](https://arxiv.org/abs/2310.06825) | arXiv | 2023-10 | [GitHub](https://github.com/mistralai/mistral-inference)<br>![Stars](https://img.shields.io/github/stars/mistralai/mistral-inference.svg?style=social&label=Star) |
| [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) | CVPR | 2023-08 | [GitHub](https://github.com/JIA-Lab-research/LISA) |
| [**Grounding Multimodal Large Language Models to the World**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/e112a4671e8779aa9f640a0e3f81bd26-Abstract-Conference.html) | ICLR | 2023-06 | [GitHub](https://github.com/microsoft/unilm/tree/master/kosmos-2)<br>![Stars](https://img.shields.io/github/stars/microsoft/unilm.svg?style=social&label=Star) |
| [**LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html) | NeurIPS | 2023-06 | [GitHub](https://github.com/microsoft/LLaVA-Med) |
| [**Direct Preference Optimization: Your Language Model is Secretly a Reward Model**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) | NeurIPS | 2023-05 | [GitHub](https://github.com/eric-mitchell/direct-preference-optimization)<br>![Stars](https://img.shields.io/github/stars/eric-mitchell/direct-preference-optimization.svg?style=social&label=Star) |
| [**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a6a435e75419a836fe47ab6793623e6-Abstract-Conference.html) | NeurIPS | 2023-05 | [GitHub](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) |
| [**DINOv2: Learning Robust Visual Features without Supervision**](https://arxiv.org/abs/2304.07193) | [TMLR](https://openreview.net/forum?id=a68SUt6zFt) | 2023-04 | [GitHub](https://github.com/facebookresearch/dinov2)<br>![Stars](https://img.shields.io/github/stars/facebookresearch/dinov2.svg?style=social&label=Star) |
| [**MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/50623630a2372839c078474efa6c0cb8-Abstract-Conference.html) | ICLR | 2023-04 | [GitHub](https://github.com/Vision-CAIR/MiniGPT-4)<br>![Stars](https://img.shields.io/github/stars/Vision-CAIR/MiniGPT-4.svg?style=social&label=Star) |
| [**Segment Anything**](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html) | ICCV | 2023-04 | [GitHub](https://github.com/facebookresearch/segment-anything) |
| [**Visual Instruction Tuning**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html) | NeurIPS | 2023-04 | [GitHub](https://github.com/haotian-liu/LLaVA) |
| [**A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image–Text Pairs**](https://arxiv.org/abs/2303.00915) | [NEJM AI](https://doi.org/10.1056/aioa2400640) | 2023-03 | [GitHub](https://github.com/microsoft/BiomedCLIP_data_pipeline)<br>![Stars](https://img.shields.io/github/stars/microsoft/BiomedCLIP_data_pipeline.svg?style=social&label=Star) |
| [**GPT-4 Technical Report**](https://cdn.openai.com/papers/gpt-4.pdf) | OpenAI | 2023-03 | — |
| [**Sigmoid Loss for Language Image Pre-Training**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html) | ICCV | 2023-03 | [GitHub](https://github.com/google-research/big_vision)<br>![Stars](https://img.shields.io/github/stars/google-research/big_vision.svg?style=social&label=Star) |
| [**Adding Conditional Control to Text-to-Image Diffusion Models**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html) | ICCV | 2023-02 | [GitHub](https://github.com/lllyasviel/ControlNet)<br>![Stars](https://img.shields.io/github/stars/lllyasviel/ControlNet.svg?style=social&label=Star) |
| [**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**](https://proceedings.mlr.press/v202/li23q.html) | ICML | 2023-01 | [GitHub](https://github.com/salesforce/LAVIS/tree/main/projects/blip2) |
| [**Introducing ChatGPT**](https://openai.com/index/chatgpt/) | OpenAI | 2022-11 | — |
| [**PaLI: A Jointly-Scaled Multilingual Language-Image Model**](https://iclr.cc/virtual/2023/poster/11441) | ICLR | 2022-09 | [Project](https://sites.research.google/pali/) |
| [**GRIT: Faster and Better Image Captioning Transformer Using Dual Visual Features**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/2605_ECCV_2022_paper.php) | ECCV | 2022-07 | [GitHub](https://github.com/quangvnai/grit)<br>![Stars](https://img.shields.io/github/stars/quangvnai/grit.svg?style=social&label=Star) |
| [**Contrastive Test-Time Adaptation**](https://openaccess.thecvf.com/content/CVPR2022/html/Chen_Contrastive_Test-Time_Adaptation_CVPR_2022_paper.html) | CVPR | 2022-04 | [GitHub](https://github.com/DianCh/AdaContrast)<br>![Stars](https://img.shields.io/github/stars/DianCh/AdaContrast.svg?style=social&label=Star) |
| [**Flamingo: a Visual Language Model for Few-Shot Learning**](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html) | NeurIPS | 2022-04 | [Project](https://deepmind.google/blog/tackling-multiple-tasks-with-a-single-visual-language-model/) |
| [**Making the Most of Text Semantics to Improve Biomedical Vision-Language Processing**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1557_ECCV_2022_paper.php) | ECCV | 2022-04 | [GitHub](https://github.com/microsoft/hi-ml/tree/main/hi-ml-multimodal) |
| [**BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation**](https://proceedings.mlr.press/v162/li22n.html) | ICML | 2022-01 | [GitHub](https://github.com/salesforce/BLIP)<br>![Stars](https://img.shields.io/github/stars/salesforce/BLIP.svg?style=social&label=Star) |
| [**PubMedCLIP: How Much Does CLIP Benefit Visual Question Answering in the Medical Domain?**](https://aclanthology.org/2023.findings-eacl.88/) | EACL Findings | 2021-12 | [GitHub](https://github.com/sarahESL/PubMedCLIP) |
| [**Florence: A New Foundation Model for Computer Vision**](https://arxiv.org/abs/2111.11432) | arXiv | 2021-11 | [Project](https://www.microsoft.com/en-us/research/blog/azure-ai-milestone-new-foundation-model-florence-v1-0-pushing-vision-and-vision-language-state-of-the-art/) |
| [**Masked Autoencoders Are Scalable Vision Learners**](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html) | CVPR | 2021-11 | [GitHub](https://github.com/facebookresearch/mae)<br>![Stars](https://img.shields.io/github/stars/facebookresearch/mae.svg?style=social&label=Star) |
| [**LoRA: Low-Rank Adaptation of Large Language Models**](https://iclr.cc/virtual/2022/poster/6319) | ICLR | 2021-06 | [GitHub](https://github.com/microsoft/LoRA) |
| [**Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision**](https://proceedings.mlr.press/v139/jia21b.html) | ICML | 2021-02 | [Project](https://research.google/blog/align-scaling-up-visual-and-vision-language-representation-learning-with-noisy-text-supervision/) |
| [**Learning Transferable Visual Models From Natural Language Supervision**](https://proceedings.mlr.press/v139/radford21a.html) | ICML | 2021-01 | [GitHub](https://github.com/openai/CLIP)<br>![Stars](https://img.shields.io/github/stars/openai/CLIP.svg?style=social&label=Star) |
| [**Taming Transformers for High-Resolution Image Synthesis**](https://openaccess.thecvf.com/content/CVPR2021/html/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.html) | CVPR | 2020-12 | [GitHub](https://github.com/CompVis/taming-transformers) |
| [**Fine-Tuning Language Models from Human Preferences**](https://arxiv.org/abs/1909.08593) | arXiv | 2019-09 | [GitHub](https://github.com/openai/lm-human-preferences)<br>![Stars](https://img.shields.io/github/stars/openai/lm-human-preferences.svg?style=social&label=Star) |
| [**Parameter-Efficient Transfer Learning for NLP**](https://proceedings.mlr.press/v97/houlsby19a.html) | ICML | 2019-02 | [GitHub](https://github.com/google-research/adapter-bert) |
| [**Progressive Growing of GANs for Improved Quality, Stability, and Variation**](https://iclr.cc/virtual/2018/poster/204) | ICLR | 2017-10 | [GitHub](https://github.com/tkarras/progressive_growing_of_gans) |
| [**GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium**](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html) | NeurIPS | 2017-06 | [GitHub](https://github.com/bioinf-jku/TTUR) |

[↑ Browse](#top)

<a id="baselines"></a>

### 6.3 Restoration and vision baselines · 55

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Improving Robustness of Vision-Language-Action Models by Restoring Corrupted Visual Inputs**](https://arxiv.org/abs/2602.01158) | arXiv | 2026-02 | [Project](https://huggingface.co/collections/AIRLab-POLIMI/corruption-restoration-transformer) |
| [**Generative Image Restoration and Super-Resolution using Physics-Informed Synthetic Data for Scanning Tunneling Microscopy**](https://arxiv.org/abs/2510.25921) | arXiv | 2025-10 | [Project](https://github.com/RitAreaSciencePark/physics-informed-stm-restoration) |
| [**BIR-Adapter: A parameter-efficient diffusion adapter for blind image restoration**](https://arxiv.org/abs/2509.06904) | [PR](https://doi.org/10.1016/j.patcog.2026.113824) | 2025-09 | — |
| [**RAM++: Robust Representation Learning via Adaptive Mask for All-in-One Image Restoration**](https://arxiv.org/abs/2509.12039) | arXiv | 2025-09 | [GitHub](https://github.com/DragonisCV/RAM)<br>![Stars](https://img.shields.io/github/stars/DragonisCV/RAM.svg?style=social&label=Star) |
| [**Large Foundation Model Empowered Discriminative Underwater Image Enhancement**](https://openalex.org/works/W4406047518) | [TGRS](https://doi.org/10.1109/tgrs.2025.3525962) | 2025-01 | [Project](https://gitee.com/wanghaoupc/UIE_SAM) |
| [**Data-free Distillation with Degradation-prompt Diffusion for Multi-weather Image Restoration**](https://arxiv.org/abs/2409.03455) | arXiv | 2024-09 | — |
| [**Learning A Low-Level Vision Generalist via Visual Task Prompt**](https://arxiv.org/abs/2408.08601) | [ACM MM](https://doi.org/10.1145/3664647.3681621) | 2024-08 | [GitHub](https://github.com/chxy95/GenLV)<br>![Stars](https://img.shields.io/github/stars/chxy95/GenLV.svg?style=social&label=Star) |
| [**Multi-Expert Adaptive Selection: Task-Balancing for All-in-One Image Restoration**](https://arxiv.org/abs/2407.19139) | [TCSVT](https://doi.org/10.1109/tcsvt.2024.3516074) | 2024-07 | [GitHub](https://github.com/zhoushen1/MEASNet)<br>![Stars](https://img.shields.io/github/stars/zhoushen1/MEASNet.svg?style=social&label=Star) |
| [**Diff-IF: Multi-modality image fusion via diffusion model with fusion knowledge prior**](https://openalex.org/works/W4396621108) | [Information Fusion](https://doi.org/10.1016/j.inffus.2024.102450) | 2024-05 | [GitHub](https://github.com/XunpengYi/Diff-IF) |
| [**Selective Hourglass Mapping for Universal Image Restoration Based on Diffusion Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Zheng_Selective_Hourglass_Mapping_for_Universal_Image_Restoration_Based_on_Diffusion_CVPR_2024_paper.html) | CVPR | 2024-03 | [GitHub](https://github.com/iSEE-Laboratory/DiffUIR)<br>![Stars](https://img.shields.io/github/stars/iSEE-Laboratory/DiffUIR.svg?style=social&label=Star) |
| [**Reti-Diff: Illumination Degradation Image Restoration with Retinex-based Latent Diffusion Model**](https://iclr.cc/virtual/2025/poster/28550) | ICLR | 2023-11 | [GitHub](https://github.com/ChunmingHe/Reti-Diff)<br>![Stars](https://img.shields.io/github/stars/ChunmingHe/Reti-Diff.svg?style=social&label=Star) |
| [**Unifying Image Processing as Visual Prompting Question Answering**](https://icml.cc/virtual/2024/poster/34237) | ICML | 2023-10 | [GitHub](https://github.com/lyh-18/PromptGIP)<br>![Stars](https://img.shields.io/github/stars/lyh-18/PromptGIP.svg?style=social&label=Star) |
| [**DegAE: A New Pretraining Paradigm for Low-Level Vision**](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_DegAE_A_New_Pretraining_Paradigm_for_Low-Level_Vision_CVPR_2023_paper.html) | CVPR | 2023-06 | [GitHub](https://github.com/lyh-18/DegAE_DegradationAutoencoder)<br>![Stars](https://img.shields.io/github/stars/lyh-18/DegAE_DegradationAutoencoder.svg?style=social&label=Star) |
| [**MetaFusion: Infrared and Visible Image Fusion via Meta-Feature Embedding From Object Detection**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_MetaFusion_Infrared_and_Visible_Image_Fusion_via_Meta-Feature_Embedding_From_CVPR_2023_paper.html) | CVPR | 2023-06 | [GitHub](https://github.com/wdzhao123/MetaFusion) |
| [**MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion**](https://hanna-xu.github.io/files/TPAMI_MURF.pdf) | TPAMI | 2023-06 | [GitHub](https://github.com/hanna-xu/MURF) |
| [**PromptIR: Prompting for All-in-One Image Restoration**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/e187897ed7780a579a0d76fd4a35d107-Abstract-Conference.html) | NeurIPS | 2023-06 | [GitHub](https://github.com/va1shn9v/PromptIR)<br>![Stars](https://img.shields.io/github/stars/va1shn9v/PromptIR.svg?style=social&label=Star) |
| [**Exploiting Diffusion Prior for Real-World Image Super-Resolution**](https://arxiv.org/abs/2305.07015) | [IJCV](https://doi.org/10.1007/s11263-024-02168-7) | 2023-05 | [GitHub](https://github.com/IceClear/StableSR)<br>![Stars](https://img.shields.io/github/stars/IceClear/StableSR.svg?style=social&label=Star) |
| [**GridFormer: Residual Dense Transformer with Grid Structure for Image Restoration in Adverse Weather Conditions**](https://arxiv.org/abs/2305.17863) | [IJCV](https://doi.org/10.1007/s11263-024-02056-0) | 2023-05 | [GitHub](https://github.com/TaoWangzj/GridFormer)<br>![Stars](https://img.shields.io/github/stars/TaoWangzj/GridFormer.svg?style=social&label=Star) |
| [**DDFM: Denoising Diffusion Model for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DDFM_Denoising_Diffusion_Model_for_Multi-Modality_Image_Fusion_ICCV_2023_paper.html) | ICCV | 2023-03 | [GitHub](https://github.com/Zhaozixiang1228/MMIF-DDFM) |
| [**DiffIR: Efficient Diffusion Model for Image Restoration**](https://openaccess.thecvf.com/content/ICCV2023/html/Xia_DiffIR_Efficient_Diffusion_Model_for_Image_Restoration_ICCV_2023_paper.html) | ICCV | 2023-03 | [GitHub](https://github.com/Zj-BinXia/DiffIR) |
| [**Image Restoration with Mean-Reverting Stochastic Differential Equations**](https://proceedings.mlr.press/v202/luo23b.html) | ICML | 2023-01 | [GitHub](https://github.com/Algolzw/image-restoration-sde)<br>![Stars](https://img.shields.io/github/stars/Algolzw/image-restoration-sde.svg?style=social&label=Star) |
| [**CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) | CVPR | 2022-11 | [GitHub](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) |
| [**ReCoNet: Recurrent Correction Network for Fast and Efficient Multi-Modality Image Fusion**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3864_ECCV_2022_paper.php) | ECCV | 2022-10 | [GitHub](https://github.com/dlut-dimt/ReCoNet) |
| [**Unbiased Multi-Modality Guidance for Image Inpainting**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5256_ECCV_2022_paper.php) | ECCV | 2022-08 | [GitHub](https://github.com/yeates/MMT) |
| [**All-in-One Image Restoration for Unknown Corruption**](https://openaccess.thecvf.com/content/CVPR2022/html/Li_All-in-One_Image_Restoration_for_Unknown_Corruption_CVPR_2022_paper.html) | CVPR | 2022-06 | [GitHub](https://github.com/XLearning-SCU/2022-CVPR-AirNet)<br>![Stars](https://img.shields.io/github/stars/XLearning-SCU/2022-CVPR-AirNet.svg?style=social&label=Star) |
| [**Not Just Streaks: Towards Ground Truth for Single Image Deraining**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1506_ECCV_2022_paper.php) | ECCV | 2022-06 | [GitHub](https://github.com/UCLA-VMG/GT-RAIN) |
| [**Unsupervised Misaligned Infrared and Visible Image Fusion via Cross-Modality Image Generation and Registration**](https://www.ijcai.org/proceedings/2022/487) | IJCAI | 2022-05 | [GitHub](https://github.com/wdhudiekou/UMF-CMGR) |
| [**Simple Baselines for Image Restoration**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3043_ECCV_2022_paper.php) | ECCV | 2022-04 | [GitHub](https://github.com/megvii-research/NAFNet)<br>![Stars](https://img.shields.io/github/stars/megvii-research/NAFNet.svg?style=social&label=Star) |
| [**PIAFusion: A progressive infrared and visible image fusion network based on illumination aware**](https://openalex.org/works/W4220893768) | [Information Fusion](https://doi.org/10.1016/j.inffus.2022.03.007) | 2022-03 | [GitHub](https://github.com/Linfeng-Tang/PIAFusion) |
| [**Target-Aware Dual Adversarial Learning and a Multi-Scenario Multi-Modality Benchmark To Fuse Infrared and Visible for Object Detection**](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) | CVPR | 2022-03 | [GitHub](https://github.com/JinyuanLiu-CV/TarDAL) |
| [**Restormer: Efficient Transformer for High-Resolution Image Restoration**](https://openaccess.thecvf.com/content/CVPR2022/html/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.html) | CVPR | 2021-11 | [GitHub](https://github.com/swz30/Restormer)<br>![Stars](https://img.shields.io/github/stars/swz30/Restormer.svg?style=social&label=Star) |
| [**From Synthetic to Real: Image Dehazing Collaborating with Unlabeled Real Data**](https://arxiv.org/abs/2108.02934) | [ACM MM](https://doi.org/10.1145/3474085.3475331) | 2021-08 | [GitHub](https://github.com/liuye123321/DMT-Net) |
| [**Uformer: A General U-Shaped Transformer for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Uformer_A_General_U-Shaped_Transformer_for_Image_Restoration_CVPR_2022_paper.html) | CVPR | 2021-06 | [GitHub](https://github.com/ZhendongWang6/Uformer)<br>![Stars](https://img.shields.io/github/stars/ZhendongWang6/Uformer.svg?style=social&label=Star) |
| [**Image Super-Resolution Via Iterative Refinement**](https://arxiv.org/abs/2104.07636) | [TPAMI](https://doi.org/10.1109/tpami.2022.3204461) | 2021-04 | [Project](https://iterative-refinement.github.io/) |
| [**Multi-Stage Progressive Image Restoration**](https://openaccess.thecvf.com/content/CVPR2021/html/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.html) | CVPR | 2021-02 | [GitHub](https://github.com/swz30/MPRNet)<br>![Stars](https://img.shields.io/github/stars/swz30/MPRNet.svg?style=social&label=Star) |
| [**Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement**](https://openalex.org/works/W3125869362) | [TIP](https://doi.org/10.1109/tip.2021.3050850) | 2021-01 | [GitHub](https://github.com/flyywh/SGM-Low-Light) |
| [**Learning Continuous Image Representation With Local Implicit Image Function**](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Learning_Continuous_Image_Representation_With_Local_Implicit_Image_Function_CVPR_2021_paper.html) | CVPR | 2020-12 | [GitHub](https://github.com/yinboc/liif)<br>![Stars](https://img.shields.io/github/stars/yinboc/liif.svg?style=social&label=Star) |
| [**Component Divide-and-Conquer for Real-World Image Super-Resolution**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/471_ECCV_2020_paper.php) | ECCV | 2020-08 | [GitHub](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution) |
| [**U2Fusion: A Unified Unsupervised Image Fusion Network**](https://hanna-xu.github.io/files/TPAMI_U2Fusion.pdf) | TPAMI | 2020-07 | [GitHub](https://github.com/hanna-xu/U2Fusion) |
| [**Human-Aware Motion Deblurring**](https://openaccess.thecvf.com/content_ICCV_2019/html/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.html) | ICCV | 2019-10 | [Data](https://github.com/joanshen0508/HA_deblur) |
| [**Heavy Rain Image Restoration: Integrating Physics Model and Conditional Adversarial Learning**](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Heavy_Rain_Image_Restoration_Integrating_Physics_Model_and_Conditional_Adversarial_CVPR_2019_paper.html) | CVPR | 2019-04 | [GitHub](https://github.com/liruoteng/HeavyRainRemoval) |
| [**Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model**](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) | ICCV | 2019-04 | [GitHub](https://github.com/csjcai/RealSR) |
| [**ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks**](https://arxiv.org/abs/1809.00219) | [ECCVW](https://doi.org/10.1007/978-3-030-11021-5_5) | 2018-09 | [GitHub](https://github.com/xinntao/ESRGAN)<br>![Stars](https://img.shields.io/github/stars/xinntao/ESRGAN.svg?style=social&label=Star) |
| [**Deep Retinex Decomposition for Low-Light Enhancement**](https://daooshee.github.io/BMVC2018website/chen_bmvc18.pdf) | BMVC | 2018-08 | [GitHub](https://github.com/weichen582/RetinexNet) |
| [**Attentive Generative Adversarial Network for Raindrop Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html) | CVPR | 2017-11 | [GitHub](https://github.com/rui1996/DeRaindrop) |
| [**DesnowNet: Context-Aware Deep Network for Snow Removal**](https://arxiv.org/abs/1708.04512) | [TIP](https://doi.org/10.1109/TIP.2018.2806202) | 2017-08 | [Project](https://sites.google.com/view/yunfuliu/desnownet) |
| [**Image De-Raining Using a Conditional Generative Adversarial Network**](https://arxiv.org/abs/1701.05957) | [TCSVT](https://doi.org/10.1109/tcsvt.2019.2920407) | 2017-01 | [GitHub](https://github.com/hezhangsprinter/ID-CGAN) |
| [**Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring**](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html) | CVPR | 2016-12 | [GitHub](https://github.com/SeungjunNah/DeepDeblur_release) |
| [**LIME: Low-Light Image Enhancement via Illumination Map Estimation**](https://openalex.org/works/W2566376500) | [TIP](https://doi.org/10.1109/TIP.2016.2639450) | 2016-12 | [Project](https://sites.google.com/view/xjguo/lime) |
| [**Deep Joint Rain Detection and Removal From a Single Image**](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html) | CVPR | 2016-09 | [GitHub](https://github.com/ZhangXinNan/RainDetectionAndRemoval) |
| [**Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising**](https://arxiv.org/abs/1608.03981) | [TIP](https://doi.org/10.1109/tip.2017.2662206) | 2016-08 | [GitHub](https://github.com/cszn/DnCNN)<br>![Stars](https://img.shields.io/github/stars/cszn/DnCNN.svg?style=social&label=Star) |
| [**A Holistic Approach to Cross-Channel Image Noise Modeling and Its Application to Image Denoising**](https://openaccess.thecvf.com/content_cvpr_2016/html/Nam_A_Holistic_Approach_CVPR_2016_paper.html) | CVPR | 2016-06 | [GitHub](https://github.com/woozzu/ccnoise) |
| [**LIME: A Method for Low-light IMage Enhancement**](https://arxiv.org/abs/1605.05034) | [ACM MM](https://doi.org/10.1145/2964284.2967188) | 2016-05 | [Project](https://sites.google.com/view/xjguo/lime) |
| [**Single Image Super-Resolution From Transformed Self-Exemplars**](https://openaccess.thecvf.com/content_cvpr_2015/html/Huang_Single_Image_Super-Resolution_2015_CVPR_paper.html) | CVPR | 2015-06 | [GitHub](https://github.com/jbhuang0604/SelfExSR) |
| [**Image Super-Resolution Using Deep Convolutional Networks**](https://arxiv.org/abs/1501.00092) | [TPAMI](https://doi.org/10.1109/TPAMI.2015.2439281) | 2014-12 | [Project](https://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html) |

[↑ Browse](#top)

<a id="extensions"></a>

### 6.4 Related extensions

<a id="other"></a>

### 6.5 Other related work · 25

| Title | Venue | &emsp;&ensp;Date&ensp;&emsp; | Code |
|:--|:--:|:--:|:--:|
| [**Rethinking Cross-Domain Evaluation for Face Forgery Detection with Semantic Fine-grained Alignment and Mixture-of-Experts**](https://arxiv.org/abs/2604.21478) | arXiv | 2026-04 | [GitHub](https://github.com/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts) |
| [**Generalizable Detection of AI Generated Images with Large Models and Fuzzy Decision Tree**](https://arxiv.org/abs/2603.28508) | [ICME](https://doi.org/10.1109/ICME66108.2026.11791909) | 2026-03 | — |
| [**SpatialStack: Layered Geometry-Language Fusion for 3D VLM Spatial Reasoning**](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_SpatialStack_Layered_Geometry-Language_Fusion_for_3D_VLM_Spatial_Reasoning_CVPR_2026_paper.html) | CVPR | 2026-03 | [GitHub](https://github.com/jzh15/SpatialStack)<br>![Stars](https://img.shields.io/github/stars/jzh15/SpatialStack.svg?style=social&label=Star) |
| [**When Detectors Forget Forensics: Blocking Semantic Shortcuts for Generalizable AI-Generated Image Detection**](https://arxiv.org/abs/2603.09242) | arXiv | 2026-03 | — |
| [**Detecting Deepfakes with Multivariate Soft Blending and CLIP-based Image-Text Alignment**](https://arxiv.org/abs/2602.15903) | arXiv | 2026-02 | — |
| [**FOCA: Frequency-Oriented Cross-Domain Forgery Detection, Localization and Explanation via Multi-Modal Large Language Model**](https://arxiv.org/abs/2602.18880) | [ICASSP](https://doi.org/10.1109/icassp55912.2026.11463826) | 2026-02 | — |
| [**ForgeryVCR: Visual-Centric Reasoning via Efficient Forensic Tools in MLLMs for Image Forgery Detection and Localization**](https://arxiv.org/abs/2602.14098) | [ACM MM](https://doi.org/10.1145/3767308.3836185) | 2026-02 | [Project](https://youqiwong.github.io/projects/ForgeryVCR/) |
| [**Synthetic Image Detection with CLIP: Understanding and Assessing Predictive Cues**](https://arxiv.org/abs/2602.12381) | [Array](https://doi.org/10.1016/j.array.2026.101222) | 2026-02 | [GitHub](https://github.com/marco-willi/clip-cues)<br>![Stars](https://img.shields.io/github/stars/marco-willi/clip-cues.svg?style=social&label=Star) |
| [**TextShield-R1: Reinforced Reasoning for Tampered Text Detection**](https://arxiv.org/abs/2602.19828) | [AAAI](https://doi.org/10.1609/aaai.v40i10.37814) | 2026-02 | [GitHub](https://github.com/ant-research/TextShield)<br>![Stars](https://img.shields.io/github/stars/ant-research/TextShield.svg?style=social&label=Star) |
| [**Universal Anti-forensics Attack against Image Forgery Detection via Multi-modal Guidance**](https://arxiv.org/abs/2602.06530) | arXiv | 2026-02 | — |
| [**LP-LLM: End-to-End Real-World Degraded License Plate Text Recognition via Large Multimodal Models**](https://arxiv.org/abs/2601.09116) | arXiv | 2026-01 | — |
| [**Generative Editing in the Joint Vision-Language Space for Zero-Shot Composed Image Retrieval**](https://arxiv.org/abs/2512.01636) | arXiv | 2025-12 | — |
| [**Lang3D-XL: Language Embedded 3D Gaussians for Large-scale Scenes**](https://arxiv.org/abs/2512.07807) | [SIGGRAPH Asia](https://doi.org/10.1145/3757377.3763973) | 2025-12 | [GitHub](https://github.com/TAU-VAILab/Lang3D-XL) |
| [**DepthLM: Metric Depth From Vision Language Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d98405b2aff29aef4b4b92a42559478e-Abstract-Conference.html) | ICLR | 2025-09 | [GitHub](https://github.com/facebookresearch/DepthLM_Official)<br>![Stars](https://img.shields.io/github/stars/facebookresearch/DepthLM_Official.svg?style=social&label=Star) |
| [**Describe-to-Score: A text-guided framework for image complexity assessment**](https://arxiv.org/abs/2509.16609) | [PR](https://doi.org/10.1016/j.patcog.2026.114549) | 2025-09 | [GitHub](https://github.com/xauat-liushipeng/D2S)<br>![Stars](https://img.shields.io/github/stars/xauat-liushipeng/D2S.svg?style=social&label=Star) |
| [**SegVLM: Deformable attentive visual enhancement for referring image segmentation using vision-language model**](https://arxiv.org/abs/2505.19242) | [Neural Networks](https://doi.org/10.1016/j.neunet.2026.109721) | 2025-05 | [GitHub](https://github.com/BRAIN-Lab-AI/SegVLM)<br>![Stars](https://img.shields.io/github/stars/BRAIN-Lab-AI/SegVLM.svg?style=social&label=Star) |
| [**Scene Text Detection in Foggy Weather Utilizing Knowledge Distillation of Diffusion Models**](https://openalex.org/works/W4407351672) | [SPL](https://doi.org/10.1109/lsp.2025.3540371) | 2025-02 | — |
| [**VLScene: Vision-Language Guidance Distillation for Camera-Based 3D Semantic Scene Completion**](https://arxiv.org/abs/2503.06219) | [AAAI](https://doi.org/10.1609/aaai.v39i8.32841) | 2025-02 | [GitHub](https://github.com/willemeng/VLScene)<br>![Stars](https://img.shields.io/github/stars/willemeng/VLScene.svg?style=social&label=Star) |
| [**Large Language Models for Lossless Image Compression: Next-Pixel Prediction in Language Space is All You Need**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119033) | NeurIPS | 2024-11 | [GitHub](https://github.com/tonyckc/P2-LLM-code)<br>![Stars](https://img.shields.io/github/stars/tonyckc/P2-LLM-code.svg?style=social&label=Star) |
| [**StoryTeller: Improving Long Video Description through Global Audio-Visual Character Identification**](https://arxiv.org/abs/2411.07076) | arXiv | 2024-11 | [GitHub](https://github.com/hyc2026/StoryTeller) |
| [**ForgeryGPT: A Multimodal LLM for Interpretable Image Forgery Detection and Localization**](https://signalprocessingsociety.org/publications-resources/ieee-transactions-image-processing/2026/09/forgerygpt-multimodal-llm-interpretable-image-forgery-detection-and-localization) | TIP | 2024-10 | — |
| [**OMG-LLaVA: Bridging Image-level, Object-level, Pixel-level Reasoning and Understanding**](https://neurips.cc/virtual/2024/poster/94820) | NeurIPS | 2024-06 | [GitHub](https://github.com/lxtGH/OMG-Seg)<br>![Stars](https://img.shields.io/github/stars/lxtGH/OMG-Seg.svg?style=social&label=Star) |
| [**Generative Cross-Modal Retrieval: Memorizing Images in Multimodal Language Models for Retrieval and Beyond**](https://aclanthology.org/2024.acl-long.639/) | ACL | 2024-02 | [GitHub](https://github.com/liyongqi67/GRACE)<br>![Stars](https://img.shields.io/github/stars/liyongqi67/GRACE.svg?style=social&label=Star) |
| [**Generative Multi-Modal Knowledge Retrieval with Large Language Models**](https://arxiv.org/abs/2401.08206) | [AAAI](https://doi.org/10.1609/aaai.v38i17.29837) | 2024-01 | [GitHub](https://github.com/xinwei666/MMGenerativeIR)<br>![Stars](https://img.shields.io/github/stars/xinwei666/MMGenerativeIR.svg?style=social&label=Star) |
| [**Explicit Visual Prompting for Low-Level Structure Segmentations**](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_Explicit_Visual_Prompting_for_Low-Level_Structure_Segmentations_CVPR_2023_paper.html) | CVPR | 2023-03 | [GitHub](https://github.com/NiFangBaAGe/Explicit-Visual-Prompt)<br>![Stars](https://img.shields.io/github/stars/NiFangBaAGe/Explicit-Visual-Prompt.svg?style=social&label=Star) |

[↑ Browse](#top)
