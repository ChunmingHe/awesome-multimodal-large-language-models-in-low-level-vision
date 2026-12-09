# <p align=center>Awesome Multimodal Large Language Models In Low-level Vision[![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/ChunmingHe/awesome-multimodal-large-language-models-in-low-level-vision)</p>

<p align=center>🔥A curated list of awesome <b>Multimodal Large Language Models(MLLMs)</b> & <b>Vision-Language Models(VLMs)</b> in low-level vision.🔥</p>

<p align=center>Please feel free to offer your suggestions in the Issues and pull requests to add links.</p>

<p align=center><b>[ Last updated at 2026/12/05 ]</b></p>

## Contents

- [Awesome Multimodal Large Language Models In Low-level Vision](#awesome-multimodal-large-language-models-in-low-level-vision)
  - [Contents](#contents)
  - [Latest Works Recommended](#latest-works-recommended)
  - [Awesome Papers](#awesome-papers)
    - [1. Direct VLM Adaptation for Low-Level Vision](#1-direct-vlm-adaptation-for-low-level-vision)
      - [1.1 Visual Encoder Adaptation: Handling Details](#11-visual-encoder-adaptation-handling-details)
        - [1.1.1 Resolution Scaling](#111-resolution-scaling)
        - [1.1.2 Feature Fusion](#112-feature-fusion)
      - [1.2 Language Branch Adaptation: Bridging Modalities](#12-language-branch-adaptation-bridging-modalities)
        - [1.2.1 Prompt Learning Strategies](#121-prompt-learning-strategies)
        - [1.2.2 Instruction Tuning for Restoration](#122-instruction-tuning-for-restoration)
      - [1.3 Output Head Adaptation: From Tokens to Pixels](#13-output-head-adaptation-from-tokens-to-pixels)
        - [1.3.1 Tokenizer–Decoder Framework](#131-tokenizerdecoder-framework)
      - [1.4 Parameter-Efficient Fine-Tuning in Restoration](#14-parameter-efficient-fine-tuning-in-restoration)
        - [1.4.1 LoRA & Adapter Integration](#141-lora--adapter-integration)
        - [1.4.2 Freezing Strategies](#142-freezing-strategies)
    - [2. VLM as Auxiliary for Low-Level Vision](#2-vlm-as-auxiliary-for-low-level-vision)
      - [2.1 VLM as Semantic Provider: Text-Guided Restoration](#21-vlm-as-semantic-provider-text-guided-restoration)
        - [2.1.1 Text-Conditioned Injection](#211-text-conditioned-injection)
        - [2.1.2 Language-Driven Manipulation](#212-language-driven-manipulation)
        - [2.1.3 Subject-Aware Restoration](#213-subject-aware-restoration)
      - [2.2 VLM as Degradation Interpreter: Visual-Prompting & Context](#22-vlm-as-degradation-interpreter-visual-prompting--context)
        - [2.2.1 Degradation Classification](#221-degradation-classification)
        - [2.2.2 Description-based Restoration](#222-description-based-restoration)
      - [2.3 VLM as Quality Evaluator: Perception and Assessment](#23-vlm-as-quality-evaluator-perception-and-assessment)
        - [2.3.1 No-Reference Quality Assessment](#231-no-reference-quality-assessment)
        - [2.3.2 Semantic Consistency Loss](#232-semantic-consistency-loss)
        - [2.3.3 Feedback Loops](#233-feedback-loops)
      - [2.4 VLM as Intelligent Controller: Agent-Based Frameworks](#24-vlm-as-intelligent-controller-agent-based-frameworks)
        - [2.4.1 Motivation as Intelligent Controller](#241-motivation-as-intelligent-controller)
        - [2.4.2 Tool Usage & Orchestration](#242-tool-usage--orchestration)
        - [2.4.3 Iterative Refinement](#243-iterative-refinement)
    - [3. Extended Applications](#3-extended-applications)
      - [3.1 Medical Image Processing](#31-medical-image-processing)
        - [3.1.1 Biomedical VLMs](#311-biomedical-vlms)
        - [3.1.2 CT and MRI](#312-ct-and-mri)
      - [3.2 Remote Sensing Data Processing](#32-remote-sensing-data-processing)
        - [3.2.1 Spatial-domain Tasks](#321-spatial-domain-tasks)
        - [3.2.2 Spectral-domain Tasks](#322-spectral-domain-tasks)
      - [3.3 Other Extended Applications](#33-other-extended-applications)
        - [3.3.1 CAD](#331-cad)
        - [3.3.2 Video Processing Tasks](#332-video-processing-tasks)
        - [3.3.3 3D Processing Tasks](#333-3d-processing-tasks)
  - [Datasets](#datasets)
  - [Related Surveys Recommended](#related-surveys-recommended)
  - [Other Awesome VLM Papers](#others)

## <a id="latest-works-recommended">Latest Works Recommended</a>

**Reti-Diff: Illumination Degradation Image Restoration with Retinex-based Latent Diffusion Model**<br />*Chunming He, Chengyu Fang, Yulun Zhang, Kai Li, Longxiang Tang, Chenyu You, Fengyang Xiao, Zhenhua Guo, Xiu Li*<br />
ICLR 2025, Spotlight. [[Paper](https://iclr.cc/virtual/2025/poster/28550)] [[Github](https://github.com/ChunmingHe/Reti-Diff)]<br />
2023-11<br />

**Diffusion Models in Low-Level Vision: A Survey**<br />*Chunming He, Yuqi Shen, Chengyu Fang, Fengyang Xiao, Longxiang Tang, Yulun Zhang, Wangmeng Zuo, Zhenhua Guo, Xiu Li*<br />TPAMI. [[Paper](https://doi.org/10.1109/tpami.2025.3545047)]<br />2024-06

## <a id="awesome-papers">Awesome Papers</a>

### <a id="1-direct-vlm-adaptation-for-low-level-vision">1. Direct VLM Adaptation for Low-Level Vision</a>

#### <a id="11-visual-encoder-adaptation-handling-details">1.1 Visual Encoder Adaptation: Handling Details</a>

##### <a id="111-resolution-scaling">1.1.1 Resolution Scaling</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/om-ai-lab/ImageRAG.svg?style=social&label=Star) <br> [**Enhancing Ultrahigh Resolution Remote Sensing Imagery Analysis With ImageRAG: A new framework**](https://doi.org/10.1109/mgrs.2025.3574742) <br> | GRSM | 2024-11 | [Github](https://github.com/om-ai-lab/ImageRAG) |
| ![Star](https://img.shields.io/github/stars/NVlabs/FeatSharp.svg?style=social&label=Star) <br> [**FeatSharp: Your Vision Model Features, Sharper**](https://icml.cc/virtual/2025/poster/44186) <br> | ICML | 2025-02 | [Github](https://github.com/NVlabs/FeatSharp) |
| ![Star](https://img.shields.io/github/stars/icandle/GenDR.svg?style=social&label=Star) <br> [**GenDR: Lighten Generative Detail Restoration**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/061d5d1b7d97117764f205d4e038f9eb-Abstract-Conference.html) <br> | ICLR | 2025-03 | [Github](https://github.com/icandle/GenDR) |
| ![Star](https://img.shields.io/github/stars/Roveer/Patch-Based-Adapter.svg?style=social&label=Star) <br> [**Ultra High-Resolution Image Inpainting with Patch-Based Content Consistency Adapter**](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Ultra_High-Resolution_Image_Inpainting_with_Patch-Based_Content_Consistency_Adapter_ICCV_2025_paper.html) <br> | ICCV | 2025-10 | [Github](https://github.com/Roveer/Patch-Based-Adapter) |
| [**Global-Local Dual Perception for MLLMs in High-Resolution Text-Rich Image Translation**](https://eccv.ecva.net/virtual/2026/poster/5236) <br> | ECCV | 2026-02 | [-](-) |
| [**ResVision: Spectrum-Matched Resizing and Context-Preserving Inspection for VLMs**](https://arxiv.org/abs/2611.26318) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="112-feature-fusion">1.1.2 Feature Fusion</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/IceClear/StableSR.svg?style=social&label=Star) <br> [**Exploiting Diffusion Prior for Real-World Image Super-Resolution**](https://doi.org/10.1007/s11263-024-02168-7) <br> | IJCV | 2023-05 | [Github](https://github.com/IceClear/StableSR) |
| ![Star](https://img.shields.io/github/stars/TempleX98/MoVA.svg?style=social&label=Star) <br> [**MoVA: Adapting Mixture of Vision Experts to Multimodal Context**](https://neurips.cc/virtual/2024/poster/93279) <br> | NeurIPS | 2024-04 | [Github](https://github.com/TempleX98/MoVA) |
| [**CLIP-aware Domain-Adaptive Super-Resolution**](https://link.springer.com/article/10.1007/s00530-025-01849-8) <br> | MMS | 2025-05 | [-](-) |
| ![Star](https://img.shields.io/github/stars/DragonisCV/RAM.svg?style=social&label=Star) <br> [**RAM++: Robust Representation Learning via Adaptive Mask for All-in-One Image Restoration**](https://arxiv.org/abs/2509.12039) <br> | arXiv | 2025-09 | [Github](https://github.com/DragonisCV/RAM) |
| [**GaussianVision: Vision-Language Alignment from Compressed Image Representations using 2D Gaussian Splatting**](https://openaccess.thecvf.com/content/CVPR2026/html/Omri_GaussianVision_Vision-Language_Alignment_from_Compressed_Image_Representations_using_2D_Gaussian_CVPR_2026_paper.html) <br> | CVPR | 2025-09 | [Github](https://github.com/Tambe-Lab/GaussianVision) |
| [**LP-LLM: End-to-End Real-World Degraded License Plate Text Recognition via Large Multimodal Models**](https://arxiv.org/abs/2601.09116) <br> | arXiv | 2026-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts.svg?style=social&label=Star) <br> [**Rethinking Cross-Domain Evaluation for Face Forgery Detection with Semantic Fine-grained Alignment and Mixture-of-Experts**](https://arxiv.org/abs/2604.21478) <br> | arXiv | 2026-04 | [Github](https://github.com/Yuhan-Luo/Semantic-Fine-grained-Alignment-and-Mixture-of-Experts) |

#### <a id="12-language-branch-adaptation-bridging-modalities">1.2 Language Branch Adaptation: Bridging Modalities</a>

##### <a id="121-prompt-learning-strategies">1.2.1 Prompt Learning Strategies</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/ZhexinLiang/CLIP-LIT.svg?style=social&label=Star) <br> [**Iterative Prompt Learning for Unsupervised Backlit Image Enhancement**](https://openaccess.thecvf.com/content/ICCV2023/html/Liang_Iterative_Prompt_Learning_for_Unsupervised_Backlit_Image_Enhancement_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/ZhexinLiang/CLIP-LIT) |
| [**Multimodal Prompt Perceiver: Empower Adaptiveness, Generalizability and Fidelity for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2024/html/Ai_Multimodal_Prompt_Perceiver_Empower_Adaptiveness_Generalizability_and_Fidelity_for_All-in-One_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/hhb072/MPerceiver-Code) |
| ![Star](https://img.shields.io/github/stars/Yaphabates/RESTORE_.svg?style=social&label=Star) <br> [**RESTORE: Towards Feature Shift for Vision-Language Prompt Learning**](https://arxiv.org/abs/2403.06136) <br> | arXiv | 2024-03 | [Github](https://github.com/Yaphabates/RESTORE_) |
| ![Star](https://img.shields.io/github/stars/MIV-XJTU/FLAME.svg?style=social&label=Star) <br> [**FLAME: Frozen Large Language Models Enable Data-Efficient Language-Image Pre-training**](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_FLAME_Frozen_Large_Language_Models_Enable_Data-Efficient_Language-Image_Pre-training_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/MIV-XJTU/FLAME) |
| ![Star](https://img.shields.io/github/stars/W-JG/RAP-SR.svg?style=social&label=Star) <br> [**RAP-SR: RestorAtion Prior Enhancement in Diffusion Models for Realistic Image Super-Resolution**](https://doi.org/10.1609/aaai.v39i7.32832) <br> | AAAI | 2024-12 | [Github](https://github.com/W-JG/RAP-SR) |
| ![Star](https://img.shields.io/github/stars/GaoMY-521/CaPL_Code.svg?style=social&label=Star) <br> [**Causality-guided Prompt Learning for Vision-language Models via Visual Granulation**](https://openaccess.thecvf.com/content/ICCV2025/html/Gao_Causality-guided_Prompt_Learning_for_Vision-language_Models_via_Visual_Granulation_ICCV_2025_paper.html) <br> | ICCV | 2025-09 | [Github](https://github.com/GaoMY-521/CaPL_Code) |
| ![Star](https://img.shields.io/github/stars/OUC-YER/SePL-DeepfakeDetection.svg?style=social&label=Star) <br> [**Generalizable Face Forgery Detection via Separable Prompt Learning**](https://arxiv.org/abs/2604.17307) <br> | arXiv | 2026-04 | [Github](https://github.com/OUC-YER/SePL-DeepfakeDetection) |
| ![Star](https://img.shields.io/github/stars/CHT05017/ICAIS26-SimonSR.svg?style=social&label=Star) <br> [**Simon-SR: Spatially Adaptive Modulation and Visual Prompt Adaptation for Text-Reinforced Super-Resolution**](https://arxiv.org/abs/2607.09351) <br> | arXiv | 2026-07 | [Github](https://github.com/CHT05017/ICAIS26-SimonSR) |
| [**UBLLIE: Unified Backlight and Low-Light Image Enhancement**](https://arxiv.org/abs/2608.04429) <br> | arXiv | 2026-08 | [-](-) |

##### <a id="122-instruction-tuning-for-restoration">1.2.2 Instruction Tuning for Restoration</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/Q-Future/Q-Instruct.svg?style=social&label=Star) <br> [**Q-Instruct: Improving Low-Level Visual Abilities for Multi-Modality Foundation Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Q-Instruct_Improving_Low-level_Visual_Abilities_for_Multi-modality_Foundation_Models_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/Q-Future/Q-Instruct) |
| [**Lumina-OmniLV: A Unified Multimodal Framework for General Low-Level Vision**](https://doi.org/10.1007/978-3-032-37041-9_22) <br> | ECCV | 2025-04 | [Github](https://github.com/Andrew0613/Lumina-Omnilv) |
| [**ImIR: Image-Instruction Tuning for All-in-One Image Restoration**](https://arxiv.org/abs/2609.25267) <br> | ACCV | 2026-09 | [-](-) |
| [**CrossPair: Unlocking Generalist Visual Transformation Learning in Image Editors**](https://arxiv.org/abs/2610.34333) <br> | arXiv | 2026-10 | [-](-) |

#### <a id="13-output-head-adaptation-from-tokens-to-pixels">1.3 Output Head Adaptation: From Tokens to Pixels</a>

##### <a id="131-tokenizerdecoder-framework">1.3.1 Tokenizer–Decoder Framework</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/dvlab-research/LISA.svg?style=social&label=Star) <br> [**LISA: Reasoning Segmentation via Large Language Model**](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html) <br> | CVPR | 2023-08 | [Github](https://github.com/dvlab-research/LISA) |
| [**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**](https://openaccess.thecvf.com/content/CVPR2024/html/Xiao_Florence-2_Advancing_a_Unified_Representation_for_a_Variety_of_Vision_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [HuggingFace](https://huggingface.co/microsoft/Florence-2-large) |
| ![Star](https://img.shields.io/github/stars/zh460045050/V2L-Tokenizer.svg?style=social&label=Star) <br> [**Beyond Text: Frozen Large Language Models in Visual Signal Comprehension**](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Beyond_Text_Frozen_Large_Language_Models_in_Visual_Signal_Comprehension_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/zh460045050/V2L-Tokenizer) |
| ![Star](https://img.shields.io/github/stars/nonwhy/PURE.svg?style=social&label=Star) <br> [**Perceive, Understand and Restore: Real-World Image Super-Resolution with Autoregressive Multimodal Generative Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Wei_Perceive_Understand_and_Restore_Real-World_Image_Super-Resolution_with_Autoregressive_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/nonwhy/PURE) |
| [**SemHiTok: A Unified Image Tokenizer via Semantic-Guided Hierarchical Codebook for Multimodal Understanding and Generation**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/49ffa271264808cf500ea528ed8ec9b3-Abstract-Conference.html) <br> | ICLR | 2025-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Joyies/TVT.svg?style=social&label=Star) <br> [**Fine-structure Preserved Real-world Image Super-resolution via Transfer VAE Training**](https://openaccess.thecvf.com/content/ICCV2025/html/Yi_Fine-structure_Preserved_Real-world_Image_Super-resolution_via_Transfer_VAE_Training_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/Joyies/TVT) |
| ![Star](https://img.shields.io/github/stars/jqtangust/Robust-U1.svg?style=social&label=Star) <br> [**Robust-U1: Can MLLMs Self-Recover Corrupted Visual Content for Robust Understanding?**](https://icml.cc/virtual/2026/poster/64986) <br> | ICML | 2026-06 | [Github](https://github.com/jqtangust/Robust-U1) |
| ![Star](https://img.shields.io/github/stars/wdrink/ARM.svg?style=social&label=Star) <br> [**ARM: An AutoRegressive Large Multimodal Model with Unified Discrete Representations**](https://arxiv.org/abs/2606.11188) <br> | arXiv | 2026-06 | [Github](https://github.com/wdrink/ARM) |
| ![Star](https://img.shields.io/github/stars/ShareLab-SII/UniAR.svg?style=social&label=Star) <br> [**Unified Multimodal Autoregressive Modeling with Shared Context-Visual Tokenizer is Key to Unification**](https://arxiv.org/abs/2606.18249) <br> | ICML | 2026-06 | [Github](https://github.com/ShareLab-SII/UniAR) |
| [**Rosetta Stone For Unified MLLMs: A Unified Tokenizer to Decipher Understanding and Generation**](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Rosetta_Stone_For_Unified_MLLMs_A_Unified_Tokenizer_to_Decipher_CVPR_2026_paper.html) <br> | CVPR | 2026-06 | [-](-) |
| [**Studying Image Tokenizers as Visual Languages in Unified Multimodal Models**](https://arxiv.org/abs/2609.09143) <br> | arXiv | 2026-09 | [-](-) |

#### <a id="14-parameter-efficient-fine-tuning-in-restoration">1.4 Parameter-Efficient Fine-Tuning in Restoration</a>

##### <a id="141-lora--adapter-integration">1.4.1 LoRA & Adapter Integration</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/NiFangBaAGe/Explicit-Visual-Prompt.svg?style=social&label=Star) <br> [**Explicit Visual Prompting for Low-Level Structure Segmentations**](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_Explicit_Visual_Prompting_for_Low-Level_Structure_Segmentations_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/NiFangBaAGe/Explicit-Visual-Prompt) |
| ![Star](https://img.shields.io/github/stars/cswry/OSEDiff.svg?style=social&label=Star) <br> [**One-Step Effective Diffusion Network for Real-World Image Super-Resolution**](https://neurips.cc/virtual/2024/poster/95036) <br> | NeurIPS | 2024-06 | [Github](https://github.com/cswry/OSEDiff) |
| ![Star](https://img.shields.io/github/stars/shallowdream204/LoRA-IR.svg?style=social&label=Star) <br> [**LoRA-IR: Taming Low-Rank Experts for Efficient All-in-One Image Restoration**](https://arxiv.org/abs/2410.15385) <br> | arXiv | 2024-10 | [Github](https://github.com/shallowdream204/LoRA-IR) |
| ![Star](https://img.shields.io/github/stars/Microtreei/TSD-SR.svg?style=social&label=Star) <br> [**TSD-SR: One-Step Diffusion with Target Score Distillation for Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Dong_TSD-SR_One-Step_Diffusion_with_Target_Score_Distillation_for_Real-World_Image_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/Microtreei/TSD-SR) |
| [**Acquire and then Adapt: Squeezing out Text-to-Image Model for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Acquire_and_then_Adapt_Squeezing_out_Text-to-Image_Model_for_Image_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [-](-) |
| [**Demystifying the Visual Quality Paradox in Multimodal Large Language Models**](https://arxiv.org/abs/2506.15645) <br> | arXiv | 2025-06 | [-](-) |
| [**RDDM: Practicing RAW Domain Diffusion Model for Real-world Image Restoration**](https://arxiv.org/abs/2508.19154) <br> | arXiv | 2025-08 | [-](-) |
| [**BIR-Adapter: A parameter-efficient diffusion adapter for blind image restoration**](https://doi.org/10.1016/j.patcog.2026.113824) <br> | PR | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/RedMediaTech/ODTSR.svg?style=social&label=Star) <br> [**One-Step Diffusion Transformer for Controllable Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_One-Step_Diffusion_Transformer_for_Controllable_Real-World_Image_Super-Resolution_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/RedMediaTech/ODTSR) |
| [**PREEN: Exemplar-Based Color Style Transfer with Smartphone Editor Presets**](https://arxiv.org/abs/2610.36896) <br> | WACV | 2026-10 | [-](-) |
| [**Beyond Resemblance: Image Fusion Reimagined**](https://arxiv.org/abs/2611.25453) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="142-freezing-strategies">1.4.2 Freezing Strategies</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/kohjingyu/fromage.svg?style=social&label=Star) <br> [**Grounding Language Models to Images for Multimodal Inputs and Outputs**](https://icml.cc/virtual/2023/poster/24921) <br> | ICML | 2023-01 | [Github](https://github.com/kohjingyu/fromage) |
| ![Star](https://img.shields.io/github/stars/NVlabs/prismer.svg?style=social&label=Star) <br> [**Prismer: A Vision-Language Model with Multi-Task Experts**](https://arxiv.org/abs/2303.02506) <br> | TMLR | 2023-03 | [Github](https://github.com/NVlabs/prismer) |
| ![Star](https://img.shields.io/github/stars/ziqipang/LM4VisualEncoding.svg?style=social&label=Star) <br> [**Frozen Transformers in Language Models Are Effective Visual Encoder Layers**](https://proceedings.iclr.cc/paper_files/paper/2024/hash/03cd3cf3f74d4f9ce5958de269960884-Abstract-Conference.html) <br> | ICLR | 2023-10 | [Github](https://github.com/ziqipang/LM4VisualEncoding) |
| ![Star](https://img.shields.io/github/stars/bytetriper/LM4LV.svg?style=social&label=Star) <br> [**LM4LV: A Frozen Large Language Model for Low-level Vision Tasks**](https://arxiv.org/abs/2405.15734) <br> | arXiv | 2024-05 | [Github](https://github.com/bytetriper/LM4LV) |
| ![Star](https://img.shields.io/github/stars/RedRoman/Omni-H3.svg?style=social&label=Star) <br> [**Omni-H3-Image: Constrained Foundation Priors Usher in a New Era of All-in-One Blind Image Restoration**](https://arxiv.org/abs/2611.28836) <br> | arXiv | 2026-11 | [Github](https://github.com/RedRoman/Omni-H3) |

---

### <a id="2-vlm-as-auxiliary-for-low-level-vision">2. VLM as Auxiliary for Low-Level Vision</a>

#### <a id="21-vlm-as-semantic-provider-text-guided-restoration">2.1 VLM as Semantic Provider: Text-Guided Restoration</a>

##### <a id="211-text-conditioned-injection">2.1.1 Text-Conditioned Injection</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/yunpeng1998/TextIR.svg?style=social&label=Star) <br> [**TextIR: A Simple Framework for Text-based Editable Image Restoration**](https://arxiv.org/abs/2302.14736) <br> | TVCG | 2023-02 | [Github](https://github.com/yunpeng1998/TextIR) |
| ![Star](https://img.shields.io/github/stars/yangxy/PASD.svg?style=social&label=Star) <br> [**Pixel-Aware Stable Diffusion for Realistic Image Super-Resolution and Personalized Stylization**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1705_ECCV_2024_paper.php) <br> | ECCV | 2023-08 | [Github](https://github.com/yangxy/PASD) |
| ![Star](https://img.shields.io/github/stars/cswry/SeeSR.svg?style=social&label=Star) <br> [**SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/cswry/SeeSR) |
| ![Star](https://img.shields.io/github/stars/MoTong-AI-studio/TextPromptIR.svg?style=social&label=Star) <br> [**Textual Prompt Guided Image Restoration**](https://doi.org/10.1016/j.engappai.2025.110981) <br> | EAAI | 2023-12 | [Github](https://github.com/MoTong-AI-studio/TextPromptIR) |
| ![Star](https://img.shields.io/github/stars/hejh8/CFWD.svg?style=social&label=Star) <br> [**Low-light Image Enhancement via CLIP-Fourier Guided Wavelet Diffusion**](https://doi.org/10.1145/3764933) <br> | TOMM | 2024-01 | [Github](https://github.com/hejh8/CFWD) |
| ![Star](https://img.shields.io/github/stars/Fanghua-Yu/SUPIR.svg?style=social&label=Star) <br> [**Scaling Up to Excellence: Practicing Model Scaling for Photo-Realistic Image Restoration In the Wild**](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_Scaling_Up_to_Excellence_Practicing_Model_Scaling_for_Photo-Realistic_Image_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/Fanghua-Yu/SUPIR) |
| ![Star](https://img.shields.io/github/stars/Zhaozixiang1228/IF-FILM.svg?style=social&label=Star) <br> [**Image Fusion via Vision-Language Model**](https://icml.cc/virtual/2024/poster/33477) <br> | ICML | 2024-02 | [Github](https://github.com/Zhaozixiang1228/IF-FILM) |
| ![Star](https://img.shields.io/github/stars/xiaogang00/pretrain_model_boost_restoration.svg?style=social&label=Star) <br> [**Boosting Image Restoration via Priors from Pre-trained Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Xu_Boosting_Image_Restoration_via_Priors_from_Pre-trained_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/xiaogang00/pretrain_model_boost_restoration) |
| ![Star](https://img.shields.io/github/stars/skipper-zc/MMGInpainting.svg?style=social&label=Star) <br> [**MMGInpainting: Multi-Modality Guided Image Inpainting Based on Diffusion Models**](https://doi.org/10.1109/tmm.2024.3382484) <br> | TMM | 2024-03 | [Github](https://github.com/skipper-zc/MMGInpainting) |
| ![Star](https://img.shields.io/github/stars/XunpengYi/Text-IF.svg?style=social&label=Star) <br> [**Text-IF: Leveraging Semantic Text Guidance for Degradation-Aware and Interactive Image Fusion**](https://openaccess.thecvf.com/content/CVPR2024/html/Yi_Text-IF_Leveraging_Semantic_Text_Guidance_for_Degradation-Aware_and_Interactive_Image_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/XunpengYi/Text-IF) |
| ![Star](https://img.shields.io/github/stars/qyp2000/XPSR.svg?style=social&label=Star) <br> [**XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1755_ECCV_2024_paper.php) <br> | ECCV | 2024-03 | [Github](https://github.com/qyp2000/XPSR) |
| ![Star](https://img.shields.io/github/stars/Algolzw/daclip-uir.svg?style=social&label=Star) <br> [**Photo-Realistic Image Restoration in the Wild with Controlled Vision-Language Models**](https://arxiv.org/abs/2404.09732) <br> | CVPRW | 2024-04 | [Github](https://github.com/Algolzw/daclip-uir) |
| [**Unsupervised Image Prior via Prompt Learning and CLIP Semantic Guidance for Low-Light Image Enhancement**](https://arxiv.org/abs/2405.11478) <br> | CVPRW | 2024-05 | [-](-) |
| ![Star](https://img.shields.io/github/stars/zyhrainbow/SSP-IR.svg?style=social&label=Star) <br> [**SSP-IR: Semantic and Structure Priors for Diffusion-based Realistic Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3538772) <br> | TCSVT | 2024-07 | [Github](https://github.com/zyhrainbow/SSP-IR) |
| [**Beyond Pixels: Text Enhances Generalization in Real-World Image Restoration**](https://arxiv.org/abs/2412.00878) <br> | arXiv | 2024-12 | [-](-) |
| ![Star](https://img.shields.io/github/stars/hengliusky/CLIP-SR.svg?style=social&label=Star) <br> [**CLIP-SR: Collaborative Linguistic and Image Processing for Super-Resolution**](https://arxiv.org/abs/2412.11609) <br> | TMM | 2024-12 | [Github](https://github.com/hengliusky/CLIP-SR) |
| [**MGFusion: a multimodal large language model-guided information perception for infrared and visible image fusion**](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2024.1521603/full) <br> | Front. Neurorobot. | 2024-12 | [-](-) |
| ![Star](https://img.shields.io/github/stars/ncfjd/TVI-Derain.svg?style=social&label=Star) <br> [**Textual-Visual Interaction for Enhanced Single Image Deraining using Adapter-Tuned VLMs**](https://doi.org/10.1007/s00371-026-04362-9) <br> | TVC | 2024-12 | [Github](https://github.com/ncfjd/TVI-Derain) |
| ![Star](https://img.shields.io/github/stars/hejh8/CycleRDM.svg?style=social&label=Star) <br> [**Unified Image Restoration and Enhancement: Degradation Calibrated Cycle Reconstruction Diffusion Model**](https://doi.org/10.1016/j.patcog.2025.112073) <br> | PR | 2024-12 | [Github](https://github.com/hejh8/CycleRDM) |
| ![Star](https://img.shields.io/github/stars/zhaolb4080/MTG-Fusion.svg?style=social&label=Star) <br> [**Multi-Text Guidance Is Important: Multi-Modality Image Fusion via Large Generative Vision-Language Model**](https://doi.org/10.1007/s11263-025-02409-3) <br> | IJCV | 2025-02 | [Github](https://github.com/zhaolb4080/MTG-Fusion) |
| [**Coarse-to-fine text injecting for realistic image super-resolution**](https://doi.org/10.1016/j.neucom.2025.129591) <br> | Neurocomputing | 2025-02 | [-](-) |
| ![Star](https://img.shields.io/github/stars/striveAgain/MegaSR.svg?style=social&label=Star) <br> [**MegaSR: Mining Customized Semantics and Expressive Guidance for Real-World Image Super-Resolution**](https://arxiv.org/abs/2503.08096) <br> | arXiv | 2025-03 | [Github](https://github.com/striveAgain/MegaSR) |
| [**The Power of Context: How Multimodality Improves Image Super-Resolution**](https://openaccess.thecvf.com/content/CVPR2025/html/Mei_The_Power_of_Context_How_Multimodality_Improves_Image_Super-Resolution_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/ywxjm/Diff-Dehazer.svg?style=social&label=Star) <br> [**Exploiting Diffusion Prior for Real-World Image Dehazing with Unpaired Training**](https://arxiv.org/abs/2503.15017) <br> | AAAI | 2025-03 | [Github](https://github.com/ywxjm/Diff-Dehazer) |
| [**DeepSPG: Exploring Deep Semantic Prior Guidance for Low-light Image Enhancement with Multimodal Learning**](https://doi.org/10.1145/3731715.3733302) <br> | ICMR | 2025-04 | [-](-) |
| [**CTD-inpainting: Towards the Coherence of Text-driven Inpainting with Blended Diffusion**](https://doi.org/10.1016/j.inffus.2025.103163) <br> | Information Fusion | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/noxsine/GPT_Restoration.svg?style=social&label=Star) <br> [**A Preliminary Study on GPT-Image Generation Model for Image Restoration**](https://doi.org/10.1109/ICME66108.2026.11791466) <br> | ICME | 2025-05 | [Github](https://github.com/noxsine/GPT_Restoration) |
| ![Star](https://img.shields.io/github/stars/bryanswkim/Chain-of-Zoom.svg?style=social&label=Star) <br> [**Chain-of-Zoom: Extreme Super-Resolution via Scale Autoregression and Preference Alignment**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118846) <br> | NeurIPS  | 2025-05 | [Github](https://github.com/bryanswkim/Chain-of-Zoom) |
| ![Star](https://img.shields.io/github/stars/cvlab-kaist/TAIR.svg?style=social&label=Star) <br> [**Text-Aware Image Restoration with Diffusion Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html) <br> | ICLR | 2025-06 | [Github](https://github.com/cvlab-kaist/TAIR) |
| ![Star](https://img.shields.io/github/stars/AMAP-ML/LD-RPS.svg?style=social&label=Star) <br> [**LD-RPS: Zero-Shot Unified Image Restoration via Latent Diffusion Recurrent Posterior Sampling**](https://openaccess.thecvf.com/content/ICCV2025/html/Li_LD-RPS_Zero-Shot_Unified_Image_Restoration_via_Latent_Diffusion_Recurrent_Posterior_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/AMAP-ML/LD-RPS) |
| [**LLaVA-based semantic feature modulation diffusion model for underwater image enhancement**](https://doi.org/10.1016/j.inffus.2025.103566) <br> | Information Fusion | 2025-07 | [-](-) |
| ![Star](https://img.shields.io/github/stars/XPixelGroup/HYPIR.svg?style=social&label=Star) <br> [**Harnessing Diffusion-Yielded Score Priors for Image Restoration**](https://doi.org/10.1145/3763346) <br> | TOG | 2025-07 | [Github](https://github.com/XPixelGroup/HYPIR) |
| ![Star](https://img.shields.io/github/stars/sunxiaoran01/VLM-IMI.svg?style=social&label=Star) <br> [**Adapting Large VLMs with Iterative and Manual Instructions for Generative Low-light Enhancement**](https://doi.org/10.1109/cvprf71909.2026.00465) <br> | CVPR Findings | 2025-07 | [Github](https://github.com/sunxiaoran01/VLM-IMI) |
| ![Star](https://img.shields.io/github/stars/Fediory/HVI-CIDNet.svg?style=social&label=Star) <br> [**HVI-CIDNet+: Beyond Extreme Darkness for Low-Light Image Enhancement**](https://doi.org/10.1109/tcsvt.2026.3710237) <br> | TCSVT | 2025-07 | [Github](https://github.com/Fediory/HVI-CIDNet) |
| ![Star](https://img.shields.io/github/stars/albrateanu/ModalFormer.svg?style=social&label=Star) <br> [**ModalFormer: Multimodal Transformer for Low-Light Image Enhancement**](https://www.mdpi.com/2313-433X/12/11/566) <br> | Journal of Imaging | 2025-07 | [Github](https://github.com/albrateanu/ModalFormer) |
| ![Star](https://img.shields.io/github/stars/Feecuin/AWM-Fuse.svg?style=social&label=Star) <br> [**AWM-Fuse: Multi-Modality Image Fusion for Adverse Weather via Global and Local Text Perception**](https://doi.org/10.1109/tip.2026.3690324) <br> | TIP | 2025-08 | [Github](https://github.com/Feecuin/AWM-Fuse) |
| [**MambaTrans: Multimodal Fusion Image Translation via Large Language Model Priors for Downstream Visual Tasks**](https://arxiv.org/abs/2508.07803) <br> | arXiv | 2025-08 | [-](-) |
| ![Star](https://img.shields.io/github/stars/W2GenAI-Lab/LucidFlux.svg?style=social&label=Star) <br> [**LucidFlux: Caption-Free Universal Image Restoration via a Large-Scale Diffusion Transformer**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8ac80f6cdd1fffc43a4ba4ba49f40186-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/W2GenAI-Lab/LucidFlux) |
| [**Zero-Shot Image Super-Resolution Using Prompt-Driven Vision-Language Foundation Models Without Task-Specific Fine-Tuning**](https://doi.org/10.1007/s11760-026-05140-9) <br> | SIVP | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/liuyunjing0306/CINet.svg?style=social&label=Star) <br> [**A structural information-guided cross-modal method for damaged inscription inpainting via vision-language models**](https://doi.org/10.1038/s40494-025-02059-1) <br> | npj Heritage Science | 2025-09 | [Github](https://github.com/liuyunjing0306/CINet) |
| [**Extreme Blind Image Restoration via Prompt-Conditioned Information Bottleneck**](https://arxiv.org/abs/2510.00728) <br> | arXiv | 2025-10 | [-](-) |
| [**GLYPH-SR: Can We Achieve Both High-Quality Image Super-Resolution and High-Fidelity Text Recovery via VLM-Guided Latent Diffusion Model?**](https://arxiv.org/abs/2510.26339) <br> | arXiv | 2025-10 | [-](-) |
| [**Vision-Language Model Guided Image Restoration**](https://doi.org/10.1016/j.imavis.2026.106091) <br> | IVC | 2025-12 | [-](-) |
| ![Star](https://img.shields.io/github/stars/cvlab-kaist/UniT.svg?style=social&label=Star) <br> [**Unified Diffusion Transformer for High-fidelity Text-Aware Image Restoration**](https://arxiv.org/abs/2512.08922) <br> | arXiv | 2025-12 | [Github](https://github.com/cvlab-kaist/UniT) |
| [**SCENE: Semantic-aware Codec Enhancement with Neural Embeddings**](https://arxiv.org/abs/2601.22189) <br> | ICASSP | 2026-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/nathan66666/DACESR.svg?style=social&label=Star) <br> [**DACESR: Degradation-Aware Conditional Embedding for Real-World Image Super-Resolution**](https://doi.org/10.1109/tip.2026.3671639) <br> | TIP | 2026-02 | [Github](https://github.com/nathan66666/DACESR) |
| [**QUSR: Quality-Aware and Uncertainty-Guided Image Super-Resolution Diffusion Model**](https://arxiv.org/abs/2603.09125) <br> | ICASSP | 2026-03 | [Github](https://github.com/oTvTog/QUSR) |
| [**Enhancing Single-Image Facial Demorphing using Multimodal Large Language Models**](https://arxiv.org/abs/2605.25442) <br> | arXiv | 2026-05 | [-](-) |
| [**Leveraging Multimodal Large Language Models for All-in-One Image Restoration via a Mixture of Frequency Experts**](https://arxiv.org/abs/2605.11444) <br> | arXiv | 2026-05 | [-](-) |
| [**CogSENet: Blind Image Deblurring with Blur-Conditioned Semantic Routing and Explicit Frequency Fusion**](https://eccv.ecva.net/virtual/2026/poster/3247) <br> | ECCV | 2026-06 | [-](-) |
| [**Text-Driven Fusion for Infrared and Visible Images: Achieving Image Scene Adaptation on Hyperbolic Space**](https://arxiv.org/abs/2606.15104) <br> | ICML | 2026-06 | [Github](https://github.com/Shaoyun2023/TEDFusion) |
| [**Stage-Aware Robust Multimodal Prior Guidance for Diffusion-Based Image Super-Resolution**](https://www.mdpi.com/2079-9292/15/14/3059) <br> | Electronics | 2026-07 | [-](-) |
| ![Star](https://img.shields.io/github/stars/fanamber831/DCMPC-Net.svg?style=social&label=Star) <br> [**Degradation-Aware Prompt Learning with Cross-Modal Compensation for Adverse Weather Removal**](https://arxiv.org/abs/2608.06939) <br> | TIP | 2026-08 | [Github](https://github.com/fanamber831/DCMPC-Net) |
| [**MagnifiQ: Patch-aware Text Guided Progressive Upscaling for High-Resolution Image Restoration**](https://arxiv.org/abs/2608.14543) <br> | ECCV WS (LoViF) | 2026-08 | [-](-) |
| [**Beyond Uniform Restoration: Empowering All-in-One Restoration with Pixel-Level Multimodal Guidance**](https://arxiv.org/abs/2608.09482) <br> | ACM MM | 2026-08 | [-](-) |
| [**Unleashing the Power of Text: Text-Guided Flow Matching for Image Fusion under Complex Degradations**](https://arxiv.org/abs/2608.00530) <br> | arXiv | 2026-08 | [-](-) |
| [**IT-TextFusion: Iterative Text-Image Interaction with Text-Guided Residual Refinement for Degradation-Aware Image Fusion**](https://arxiv.org/abs/2609.01092) <br> | AIAS | 2026-09 | [-](-) |
| [**Rethinking Underwater Image Enhancement: Learning through Text-Guided Degradation Curriculum**](https://arxiv.org/abs/2610.29569) <br> | arXiv | 2026-10 | [-](-) |
| [**Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning**](https://neurips.cc/virtual/2026/poster/150742) <br> | NeurIPS | 2026-11 | [-](-) |
| [**Generate, Align, and Restore: MLLM-Empowered Diffusion for Generalizable Low-light Image Enhancement**](https://arxiv.org/abs/2611.19285) <br> | arXiv | 2026-11 | [-](-) |
| [**An Efficient Training Paradigm for Image Restoration via Improved Fr'echet Loss**](https://arxiv.org/abs/2611.20805) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="212-language-driven-manipulation">2.1.2 Language-Driven Manipulation</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/timothybrooks/instruct-pix2pix.svg?style=social&label=Star) <br> [**InstructPix2Pix: Learning to Follow Image Editing Instructions**](https://openaccess.thecvf.com/content/CVPR2023/html/Brooks_InstructPix2Pix_Learning_To_Follow_Image_Editing_Instructions_CVPR_2023_paper.html) <br> | CVPR | 2022-11 | [Github](https://github.com/timothybrooks/instruct-pix2pix) |
| ![Star](https://img.shields.io/github/stars/zipengxuc/StylerDALLE.svg?style=social&label=Star) <br> [**StylerDALLE: Language-Guided Style Transfer Using a Vector-Quantized Tokenizer of a Large-Scale Generative Model**](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_StylerDALLE_Language-Guided_Style_Transfer_Using_a_Vector-Quantized_Tokenizer_of_a_ICCV_2023_paper.html) <br> | ICCV | 2023-03 | [Github](https://github.com/zipengxuc/StylerDALLE) |
| ![Star](https://img.shields.io/github/stars/changzheng123/L-CAD.svg?style=social&label=Star) <br> [**L-CAD: Language-based Colorization with Any-level Descriptions using Diffusion Priors**](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f3bfbd65743e60c685a3845bd61ce15f-Abstract-Conference.html) <br> | NeurIPS | 2023-05 | [Github](https://github.com/changzheng123/L-CAD) |
| ![Star](https://img.shields.io/github/stars/changzheng123/L-CoIns.svg?style=social&label=Star) <br> [**L-CoIns: Language-Based Colorization With Instance Awareness**](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_L-CoIns_Language-Based_Colorization_With_Instance_Awareness_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/changzheng123/L-CoIns) |
| ![Star](https://img.shields.io/github/stars/XPixelGroup/DiffBIR.svg?style=social&label=Star) <br> [**DiffBIR: Towards Blind Image Restoration with Generative Diffusion Prior**](https://arxiv.org/abs/2308.15070) <br> | ECCV | 2023-08 | [Github](https://github.com/XPixelGroup/DiffBIR) |
| ![Star](https://img.shields.io/github/stars/dvlab-research/LLMGA.svg?style=social&label=Star) <br> [**LLMGA: Multimodal Large Language Model based Generation Assistant**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5554_ECCV_2024_paper.php) <br> | ECCV | 2023-11 | [Github](https://github.com/dvlab-research/LLMGA) |
| [**SPIRE: Semantic Prompt-Driven Image Restoration**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5700_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [-](-) |
| ![Star](https://img.shields.io/github/stars/mv-lab/InstructIR.svg?style=social&label=Star) <br> [**InstructIR: High-Quality Image Restoration Following Human Instructions**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5238_ECCV_2024_paper.php) <br> | ECCV | 2024-01 | [Github](https://github.com/mv-lab/InstructIR) |
| ![Star](https://img.shields.io/github/stars/KVGandikota/Text-guidedSR.svg?style=social&label=Star) <br> [**Text-guided Explorable Image Super-resolution**](https://openaccess.thecvf.com/content/CVPR2024/html/Gandikota_Text-guided_Explorable_Image_Super-resolution_CVPR_2024_paper.html) <br> | CVPR | 2024-03 | [Github](https://github.com/KVGandikota/Text-guidedSR) |
| ![Star](https://img.shields.io/github/stars/RotsteinNoam/Paint-by-Inpaint.svg?style=social&label=Star) <br> [**Paint by Inpaint: Learning to Add Image Objects by Removing Them First**](https://openaccess.thecvf.com/content/CVPR2025/html/Wasserman_Paint_by_Inpaint_Learning_to_Add_Image_Objects_by_Removing_CVPR_2025_paper.html) <br> | CVPR | 2024-04 | [Github](https://github.com/RotsteinNoam/Paint-by-Inpaint) |
| [**Brush2Prompt: Contextual Prompt Generator for Object Inpainting**](https://openaccess.thecvf.com/content/CVPR2024/html/Chiu_Brush2Prompt_Contextual_Prompt_Generator_for_Object_Inpainting_CVPR_2024_paper.html) <br> | CVPR | 2024-06 | [-](-) |
| [**Range-Null Latent Prior-guided Consistency Model for Low Light Image Enhancement**](https://openreview.net/forum?id=Y8i3rF4Umc) <br> | arXiv | 2024-09 | [-](-) |
| [**PainterNet: Adaptive Image Inpainting with Actual-Token Attention and Diverse Mask Control**](https://arxiv.org/abs/2412.01223) <br> | arXiv | 2024-12 | [-](-) |
| ![Star](https://img.shields.io/github/stars/SherryXTChen/Instruct-CLIP.svg?style=social&label=Star) <br> [**Instruct-CLIP: Improving Instruction-Guided Image Editing with Automated Data Refinement Using Contrastive Learning**](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Instruct-CLIP_Improving_Instruction-Guided_Image_Editing_with_Automated_Data_Refinement_Using_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/SherryXTChen/Instruct-CLIP) |
| [**Instruct2See: Learning to Remove Any Obstructions Across Distributions**](https://icml.cc/virtual/2025/poster/45263) <br> | ICML | 2025-05 | [Project](https://jhscut.github.io/Instruct2See/) |
| [**MIND-Edit: MLLM Insight-Driven Editing via Language-Vision Projection**](https://arxiv.org/abs/2505.19149) <br> | arXiv | 2025-05 | [-](-) |
| [**FOCUS: Unified Vision-Language Modeling for Interactive Editing Driven by Referential Segmentation**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119062) <br> | NeurIPS | 2025-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/HiDream-ai/VAREdit.svg?style=social&label=Star) <br> [**Visual Autoregressive Modeling for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8a0501a7e57e3669849e0ecf6f1a6295-Abstract-Conference.html) <br> | ICLR | 2025-08 | [Github](https://github.com/HiDream-ai/VAREdit) |
| ![Star](https://img.shields.io/github/stars/AdvancedPhotonSource/aether.svg?style=social&label=Star) <br> [**Fidelity-Preserving Enhancement of Ptychography with Foundational Text-to-Image Models**](https://doi.org/10.1364/optica.579456) <br> | Optica | 2025-09 | [Github](https://github.com/AdvancedPhotonSource/aether) |
| [**LaTo: Landmark-Tokenized Diffusion Transformer for Fine-Grained Human Face Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/074b0ec9ba8709ce2d14cd46ea7294e9-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/alibaba/landmark-tokenized-dit) |
| [**Query-Kontext: An Unified Multimodal Model for Image Generation and Editing**](https://eccv.ecva.net/virtual/2026/poster/3482) <br> | ECCV | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/snap-research/kontinuouskontext.svg?style=social&label=Star) <br> [**Kontinuous Kontext: Continuous Strength Control for Instruction-based Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Parihar_Kontinuous_Kontext_Continuous_Strength_Control_for_Instruction-based_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2025-10 | [Github](https://github.com/snap-research/kontinuouskontext) |
| ![Star](https://img.shields.io/github/stars/thuyvuphuong/Region-in-Context.svg?style=social&label=Star) <br> [**Region in Context: Text-condition Image editing with Human-like semantic reasoning**](https://arxiv.org/abs/2510.16772) <br> | arXiv | 2025-10 | [Github](https://github.com/thuyvuphuong/Region-in-Context) |
| [**UniSER: A Foundation Model for Unified Soft Effects Removal**](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_UniSER_A_Foundation_Model_for_Unified_Soft_Effects_Removal_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/zhiyuanyou/PhotoFramer-Code.svg?style=social&label=Star) <br> [**PhotoFramer: Multi-modal Image Composition Instruction**](https://openaccess.thecvf.com/content/CVPR2026/html/You_PhotoFramer_Multi-modal_Image_Composition_Instruction_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/zhiyuanyou/PhotoFramer-Code) |
| [**Generative Editing in the Joint Vision-Language Space for Zero-Shot Composed Image Retrieval**](https://arxiv.org/abs/2512.01636) <br> | arXiv | 2025-12 | [-](-) |
| [**How Well Do Models Follow Visual Instructions? VIBE: A Systematic Benchmark for Visual Instruction-Driven Image Editing**](https://arxiv.org/abs/2602.01851) <br> | arXiv | 2026-02 | [Github](https://github.com/hwanyu112/VIBE-Benchmark) |
| [**MCIE: Multimodal LLM-Driven Complex Instruction Image Editing with Spatial Guidance**](https://doi.org/10.1609/aaai.v40i4.37225) <br> | AAAI | 2026-02 | [-](-) |
| [**EditCaption: Human-Refined SFT and HAE-DPO for Image Editing Instruction Synthesis**](https://arxiv.org/abs/2604.08213) <br> | arXiv | 2026-04 | [-](-) |
| [**ScribbleEdit: Synthetic Data for Image Editing with Scribbles and Text**](https://arxiv.org/abs/2605.01135) <br> | arXiv | 2026-05 | [Github](https://github.com/GeorgeMLP/sketch_edit) |
| [**Multimodal Image Colorization: Quantifying the Impact of Text-Conditioned Guidance on Grayscale-to-Color Translation**](https://arxiv.org/abs/2606.20722) <br> | arXiv | 2026-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/lvxiangyu11/SeamEdit.svg?style=social&label=Star) <br> [**SeamEdit: A Black-Box VLM-Agnostic Pipeline for Large-Image Semantic Editing**](https://arxiv.org/abs/2606.13041) <br> | arXiv | 2026-06 | [Github](https://github.com/lvxiangyu11/SeamEdit) |
| ![Star](https://img.shields.io/github/stars/Tele-AI/TeleStyleV2.svg?style=social&label=Star) <br> [**TeleStyle V2: Beyond Content-Preserving Style Transfer with Self-Distillation and Distribution-Matching-Distillation**](https://arxiv.org/abs/2606.20709) <br> | arXiv | 2026-06 | [Github](https://github.com/Tele-AI/TeleStyleV2) |
| [**When Recovery Matters: The Blind Spot of Surrogate Privacy in MLLM Editing**](https://arxiv.org/abs/2606.07171) <br> | arXiv | 2026-06 | [-](-) |
| [**InstantRetouch: Efficient and High-Fidelity Instruction-Guided Image Retouching with Bilateral Space**](https://arxiv.org/abs/2606.05071) <br> | CVPR | 2026-06 | [Github](https://github.com/OpenImagingLab/InstantRetouch) |
| [**Geniebrush: a text-guided multimodal image restoration and editing framework for complex scenes**](https://link.springer.com/article/10.1007/s10462-026-11602-w) <br> | AIR | 2026-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/HeyufeiAnto/Confusion.svg?style=social&label=Star) <br> [**ConFusion: Continuous Fusion Space Learning for Fine-Grained Controllable Infrared and Visible Image Fusion**](https://arxiv.org/abs/2607.23600) <br> | ACM MM | 2026-07 | [Github](https://github.com/HeyufeiAnto/Confusion) |
| ![Star](https://img.shields.io/github/stars/DragonisCV/EyeControl.svg?style=social&label=Star) <br> [**Dotting the Eye: An Intent-Driven Image Retouching Agent for Visual Focus Enhancement**](https://arxiv.org/abs/2609.01148) <br> | ECCV | 2026-09 | [Github](https://github.com/DragonisCV/EyeControl) |
| [**Paint-Anything: Unified Any-Color Control for Image Generation and Editing**](https://arxiv.org/abs/2609.20816) <br> | arXiv | 2026-09 | [-](-) |
| [**FlowTool: Controlling Tool Parameter in Image Retouching via Flow Matching**](https://arxiv.org/abs/2609.35673) <br> | arXiv | 2026-09 | [-](-) |

##### <a id="213-subject-aware-restoration">2.1.3 Subject-Aware Restoration</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Overcoming False Illusions in Real-World Face Restoration with Multi-Modal Guided Diffusion Model**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ded9f389a6f9fd1ef6151bac4e7a04a-Abstract-Conference.html) <br> | ICLR | 2024-10 | [-](-) |
| [**LLV-FSR: Exploiting Large Language-Vision Prior for Face Super-resolution**](http://arxiv.org/abs/2411.09293) <br> | arXiv | 2024-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/shuaizhengliu/InstructRestore.svg?style=social&label=Star) <br> [**InstructRestore: Region-Customized Image Restoration with Human Instructions**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3fb97beb678a1c46bf25f40b3a8c6f98-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/shuaizhengliu/InstructRestore) |
| [**PromptLNet: Region-Adaptive Aesthetic Enhancement via Prompt Guidance in Low-Light Enhancement Net**](https://arxiv.org/abs/2503.08276) <br> | arXiv | 2025-03 | [-](-) |
| [**TSCnet: A Text-driven Semantic-level Controllable Framework for Customized Low-Light Image Enhancement**](http://arxiv.org/abs/2503.08168) <br> | Neurocomputing | 2025-03 | [Project](https://miaorain.github.io/lowlight09.github.io/) |
| [**EAM: Enhancing Anything with Diffusion Transformers for Blind Super-Resolution**](https://arxiv.org/abs/2505.05209) <br> | arXiv | 2025-05 | [-](-) |
| [**Empowering Semantic-Sensitive Underwater Image Enhancement with VLM**](https://doi.org/10.1609/aaai.v40i5.37376) <br> | AAAI | 2026-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/jd-opensource/JoyAI-Image.svg?style=social&label=Star) <br> [**JoyAI-Image: Awaking Spatial Intelligence in Unified Multimodal Understanding and Generation**](https://arxiv.org/abs/2605.04128) <br> | arXiv | 2026-05 | [Github](https://github.com/jd-opensource/JoyAI-Image) |
| [**When Diffusion Models Forget Who You Are: Identity Preservation in Face Inpainting under Large Occlusions**](https://arxiv.org/abs/2608.04820) <br> | arXiv | 2026-08 | [-](-) |
| [**Fixing the Last Mile: Failure-Aware Image Restoration with Region-Specific Guidance**](https://arxiv.org/abs/2611.26456) <br> | arXiv | 2026-11 | [-](-) |
| [**FreeDeshadow: Shadow Removal for User-Specified Objects With Multimodal Prompts**](https://arxiv.org/abs/2611.14608) <br> | arXiv | 2026-11 | [-](-) |

#### <a id="22-vlm-as-degradation-interpreter-visual-prompting--context">2.2 VLM as Degradation Interpreter: Visual-Prompting & Context</a>

##### <a id="221-degradation-classification">2.2.1 Degradation Classification</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Exploring the Application of Large-Scale Pre-Trained Models on Adverse Weather Removal**](https://arxiv.org/abs/2306.09008) <br> | TIP | 2023-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/noxsine/LDP.svg?style=social&label=Star) <br> [**LDP: Language-driven Dual-Pixel Image Defocus Deblurring Network**](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_LDP_Language-driven_Dual-Pixel_Image_Defocus_Deblurring_Network_CVPR_2024_paper.html) <br> | CVPR | 2023-07 | [Github](https://github.com/noxsine/LDP) |
| ![Star](https://img.shields.io/github/stars/jiangyitong/AutoDIR.svg?style=social&label=Star) <br> [**AutoDIR: Automatic All-in-One Image Restoration with Latent Diffusion**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5684_ECCV_2024_paper.php) <br> | ECCV | 2023-10 | [Github](https://github.com/jiangyitong/AutoDIR) |
| ![Star](https://img.shields.io/github/stars/lyh-18/PromptGIP.svg?style=social&label=Star) <br> [**Unifying Image Processing as Visual Prompting Question Answering**](https://icml.cc/virtual/2024/poster/34237) <br> | ICML | 2023-10 | [Github](https://github.com/lyh-18/PromptGIP) |
| ![Star](https://img.shields.io/github/stars/Algolzw/daclip-uir.svg?style=social&label=Star) <br> [**Controlling Vision-Language Models for Multi-Task Image Restoration**](https://iclr.cc/virtual/2024/poster/17626) <br> | ICLR | 2023-10 | [Github](https://github.com/Algolzw/daclip-uir) |
| ![Star](https://img.shields.io/github/stars/puppy210/DaLPSR.svg?style=social&label=Star) <br> [**DaLPSR: Leverage Degradation-Aligned Language Prompt for Real-World Image Super-Resolution**](https://doi.org/10.1016/j.imavis.2026.105978) <br> | IVC | 2024-06 | [Github](https://github.com/puppy210/DaLPSR) |
| [**DAP-LED: Learning Degradation-Aware Priors with CLIP for Joint Low-light Enhancement and Deblurring**](http://arxiv.org/abs/2409.13496) <br> | ICRA | 2024-09 | [Github](https://github.com/DavisWANG0/DAP-LED) |
| [**LMHaze: Intensity-aware Image Dehazing with a Large-scale Multi-intensity Real Haze Dataset**](https://doi.org/10.1145/3696409.3700178) <br> | MMAsia | 2024-10 | [Github](https://github.com/wangzrk/LMHaze) |
| [**Multi-modal degradation feature learning for unified image restoration based on contrastive learning**](https://doi.org/10.1016/j.neucom.2024.128955) <br> | Neurocomputing | 2024-11 | [-](-) |
| [**All-in-one Weather-degraded Image Restoration via Adaptive Degradation-aware Self-prompting Model**](https://arxiv.org/abs/2411.07445) <br> | TMM | 2024-11 | [-](-) |
| [**AllRestorer: All-in-One Transformer for Image Restoration under Composite Degradations**](https://doi.org/10.1109/tpami.2026.3658598) <br> | TPAMI | 2024-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/jackliu63656/ADPforAIR.svg?style=social&label=Star) <br> [**Adaptive Fuzzy Degradation Perception Based on CLIP Prior for All-in-One Image Restoration**](https://doi.org/10.1109/tfuzz.2024.3512864) <br> | TFS | 2024-12 | [Github](https://github.com/jackliu63656/ADPforAIR) |
| ![Star](https://img.shields.io/github/stars/xianggkl/VLU-Net.svg?style=social&label=Star) <br> [**Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks**](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Vision-Language_Gradient_Descent-driven_All-in-One_Deep_Unfolding_Networks_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/xianggkl/VLU-Net) |
| [**DA2Diff: Exploring Degradation-aware Adaptive Diffusion Priors for All-in-One Weather Restoration**](https://arxiv.org/abs/2504.05135) <br> | arXiv | 2025-04 | [-](-) |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://doi.org/10.1109/icme59968.2025.11209564) <br> | ICME | 2025-04 | [-](-) |
| [**Controlling vision-language model for enhancing image restoration**](https://doi.org/10.1016/j.imavis.2025.105538) <br> | IVC | 2025-04 | [-](-) |
| [**CLIP-driven rain perception: Adaptive deraining with pattern-aware network routing and mask-guided cross-attention**](https://www.sciencedirect.com/science/article/pii/S0031320325015493) <br> | PR | 2025-06 | [-](-) |
| [**Degradation-Aware Image Enhancement via Vision-Language Classification**](https://doi.org/10.1109/mipr67560.2025.00050) <br> | MIPR | 2025-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/yz-wang/M2Restore.svg?style=social&label=Star) <br> [**M2Restore: Mixture-of-Experts-based Mamba-CNN Fusion Framework for All-in-One Image Restoration**](https://doi.org/10.1109/tip.2025.3638662) <br> | TIP | 2025-06 | [Github](https://github.com/yz-wang/M2Restore) |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) <br> | Scientific Reports | 2025-08 | [-](-) |
| [**Mixture of Ranks with Degradation-Aware Routing for One-Step Real-World Image Super-Resolution**](https://ojs.aaai.org/index.php/AAAI/article/view/42469) <br> | AAAI | 2025-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/LowLevelAI/VAR-LIDE.svg?style=social&label=Star) <br> [**Zero-Reference Joint Low-Light Enhancement and Deblurring via Visual Autoregressive Modeling with VLM-Derived Modulation**](https://doi.org/10.1609/aaai.v40i5.37363) <br> | AAAI | 2025-11 | [Github](https://github.com/LowLevelAI/VAR-LIDE) |
| [**CLIP-Guided Unsupervised Semantic-Aware Exposure Correction**](https://arxiv.org/abs/2601.19129) <br> | ICASSP | 2026-01 | [-](-) |
| [**Detecting Deepfakes with Multivariate Soft Blending and CLIP-based Image-Text Alignment**](https://arxiv.org/abs/2602.15903) <br> | arXiv | 2026-02 | [-](-) |
| ![Star](https://img.shields.io/github/stars/qcf-568/TextShield.svg?style=social&label=Star) <br> [**TextShield-R1: Reinforced Reasoning for Tampered Text Detection**](https://doi.org/10.1609/aaai.v40i10.37814) <br> | AAAI | 2026-02 | [Github](https://github.com/qcf-568/TextShield) |
| [**Understanding Degradation with Vision Language Model**](https://arxiv.org/abs/2602.04565) <br> | arXiv | 2026-02 | [-](-) |
| [**Generalizable Detection of AI Generated Images with Large Models and Fuzzy Decision Tree**](https://doi.org/10.1109/ICME66108.2026.11791909) <br> | ICME | 2026-03 | [-](-) |
| [**DistortBench: Benchmarking Vision Language Models on Image Distortion Identification**](https://arxiv.org/abs/2604.19966) <br> | ICML WS (EMM-QA) | 2026-04 | [-](-) |
| [**DPC-Net: Dual-Prior Collaborative Network for All-in-One Image Restoration**](https://arxiv.org/abs/2608.20141) <br> | arXiv | 2026-08 | [-](-) |

##### <a id="222-description-based-restoration">2.2.2 Description-based Restoration</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/zhengchen1999/PromptSR.svg?style=social&label=Star) <br> [**Image Super-Resolution with Text Prompt Diffusion**](https://arxiv.org/abs/2311.14282) <br> | arXiv | 2023-11 | [Github](https://github.com/zhengchen1999/PromptSR) |
| ![Star](https://img.shields.io/github/stars/noxsine/LDR.svg?style=social&label=Star) <br> [**Language-driven All-in-one Adverse Weather Removal**](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_Language-driven_All-in-one_Adverse_Weather_Removal_CVPR_2024_paper.html) <br> | CVPR | 2023-12 | [Github](https://github.com/noxsine/LDR) |
| [**LLMRA: Multi-modal Large Language Model based Restoration Assistant**](https://arxiv.org/abs/2401.11401) <br> | arXiv | 2024-01 | [-](-) |
| [**Diff-Restorer: Unleashing Visual Prompts for Diffusion-based Universal Image Restoration**](https://doi.org/10.1109/tcsvt.2025.3629686) <br> | TCSVT | 2024-07 | [-](-) |
| [**Training-Free Large Model Priors for Multiple-in-One Image Restoration**](https://arxiv.org/abs/2407.13181) <br> | arXiv | 2024-07 | [-](-) |
| ![Star](https://img.shields.io/github/stars/IntMeGroup/UniProcessor.svg?style=social&label=Star) <br> [**UniProcessor: A Text-induced Unified Low-level Image Processor**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8399_ECCV_2024_paper.php) <br> | ECCV | 2024-07 | [Github](https://github.com/IntMeGroup/UniProcessor) |
| ![Star](https://img.shields.io/github/stars/sudraj2002/AWRaCLe.svg?style=social&label=Star) <br> [**AWRaCLe: All-Weather Image Restoration using Visual In-Context Learning**](https://doi.org/10.1609/aaai.v39i6.32716) <br> | AAAI | 2024-08 | [Github](https://github.com/sudraj2002/AWRaCLe) |
| ![Star](https://img.shields.io/github/stars/shallowdream204/DreamClear.svg?style=social&label=Star) <br> [**DreamClear: High-Capacity Real-World Image Restoration with Privacy-Safe Dataset Curation**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6452474601429509f3035dc81c233226-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/shallowdream204/DreamClear) |
| [**Leveraging vision-language prompts for real-world image restoration and enhancement**](https://doi.org/10.1016/j.cviu.2024.104222) <br> | Computer Vision and Image Understanding | 2024-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/igor-morawski/tmm-sem.svg?style=social&label=Star) <br> [**Leveraging Content and Context Cues for Low-Light Image Enhancement**](https://arxiv.org/abs/2412.07693) <br> | TMM | 2024-12 | [Github](https://github.com/igor-morawski/tmm-sem) |
| [**RamIR: Reasoning and action prompting with Mamba for all-in-one image restoration**](https://doi.org/10.1007/s10489-024-06226-y) <br> | Applied Intelligence | 2025-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Linfeng-Tang/ControlFusion.svg?style=social&label=Star) <br> [**ControlFusion: A Controllable Image Fusion Network with Language-Vision Degradation Prompts**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab96f6d04380de817ed3a1bad9b92f2e-Abstract-Conference.html) <br> | NeurIPS | 2025-03 | [Github](https://github.com/Linfeng-Tang/ControlFusion) |
| ![Star](https://img.shields.io/github/stars/RongxinL/CyclicPrompt.svg?style=social&label=Star) <br> [**Prompt to Restore, Restore to Prompt: Cyclic Prompting for Universal Adverse Weather Removal**](https://doi.org/10.1109/tip.2025.3627860) <br> | TIP | 2025-03 | [Github](https://github.com/RongxinL/CyclicPrompt) |
| [**UniCoRN: Latent Diffusion-based Unified Controllable Image Restoration Network across Multiple Degradations**](https://openaccess.thecvf.com/content/WACV2026/html/Mandal_UniCoRN_Latent_Diffusion-based_Unified_Controllable_Image_Restoration_Network_across_Multiple_WACV_2026_paper.html) <br> | WACV | 2025-03 | [Project](https://codejaeger.github.io/unicorn-gh/) |
| ![Star](https://img.shields.io/github/stars/HXDreamChaser/CLIP-RestoreX.svg?style=social&label=Star) <br> [**CLIP-RestoreX: Restore Image Structure and Perception in Exposure Correction**](https://ojs.aaai.org/index.php/AAAI/article/view/32392) <br> | AAAI | 2025-04 | [Github](https://github.com/HXDreamChaser/CLIP-RestoreX) |
| ![Star](https://img.shields.io/github/stars/kongdehong/DPIR.svg?style=social&label=Star) <br> [**Dual Prompting Image Restoration with Diffusion Transformers**](https://openaccess.thecvf.com/content/CVPR2025/html/Kong_Dual_Prompting_Image_Restoration_with_Diffusion_Transformers_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/kongdehong/DPIR) |
| [**VL-UR: Vision-Language-guided Universal Restoration of Images Degraded by Adverse Weather Conditions**](https://doi.org/10.1109/icme59968.2025.11209564) <br> | ICME | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/buuzhangsen/AM-PromptIR.svg?style=social&label=Star) <br> [**Adaptive multi-modal prompting for universal image restoration amidst diverse degradations**](https://doi.org/10.1007/s00371-025-04023-3) <br> | TVC | 2025-05 | [Github](https://github.com/buuzhangsen/AM-PromptIR) |
| ![Star](https://img.shields.io/github/stars/CV-Rookie/A-single-image-deraining-algorithm-guided-by-text-generation-based-on-depth-information-conditions.svg?style=social&label=Star) <br> [**A single image deraining algorithm guided by text generation based on depth information conditions**](https://doi.org/10.1016/j.asoc.2025.113506) <br> | ASOC | 2025-07 | [Github](https://github.com/CV-Rookie/A-single-image-deraining-algorithm-guided-by-text-generation-based-on-depth-information-conditions) |
| [**RAGSR: Regional Attention Guided Diffusion for Image Super-Resolution**](https://arxiv.org/abs/2508.16158) <br> | arXiv | 2025-08 | [-](-) |
| [**Real-world super-resolution with VLM-based degradation prior learning**](https://www.nature.com/articles/s41598-025-14581-0) <br> | Scientific Reports | 2025-08 | [-](-) |
| [**VLM-Augmented Degradation Modeling for Image Restoration Under Adverse Weather Conditions**](https://doi.org/10.1109/icac65379.2025.11196306) <br> | ICAC | 2025-08 | [-](-) |
| [**Dual-Domain Perspective on Degradation-Aware Fusion: A VLM-Guided Robust Infrared and Visible Image Fusion Framework**](https://doi.org/10.1016/j.infrared.2026.106561) <br> | Infrared Physics &amp; Technology | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Lmmh058/VGDCFusion.svg?style=social&label=Star) <br> [**Coupled Degradation Modeling and Fusion: A VLM-Guided Degradation-Coupled Network for Degradation-Aware Infrared and Visible Image Fusion**](https://www.nature.com/articles/s41598-026-38181-8) <br> | Scientific Reports | 2025-10 | [Github](https://github.com/Lmmh058/VGDCFusion) |
| ![Star](https://img.shields.io/github/stars/Lmmh058/VGDCFusion.svg?style=social&label=Star) <br> [**Coupled Degradation Modeling and Fusion: A VLM-Guided Degradation-Coupled Network for Degradation-Aware Infrared and Visible Image Fusion**](https://www.nature.com/articles/s41598-026-38181-8) <br> | Scientific Reports | 2025-10 | [Github](https://github.com/Lmmh058/VGDCFusion) |
| ![Star](https://img.shields.io/github/stars/Young-spec-design/Image-Fusion-Network.svg?style=social&label=Star) <br> [**Multimodal image fusion network with prior-guided dynamic degradation removal for extreme environment perception**](https://doi.org/10.1038/s41598-025-24436-3) <br> | Scientific Reports | 2025-10 | [Github](https://github.com/Young-spec-design/Image-Fusion-Network) |
| ![Star](https://img.shields.io/github/stars/doudou845133/MdaIF.svg?style=social&label=Star) <br> [**MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics**](https://doi.org/10.1609/aaai.v40i8.37548) <br> | AAAI | 2025-11 | [Github](https://github.com/doudou845133/MdaIF) |
| [**Nested Unfolding Network for Real-World Concealed Object Segmentation**](https://doi.org/10.1007/978-3-032-37372-4_12) <br> | ECCV | 2025-11 | [Github](https://github.com/ChunmingHe/NUN) |
| [**DORIS: Polarization Aware Multimodal Degradation Perception for Underwater Image Restoration**](https://arxiv.org/abs/2610.17991) <br> | arXiv | 2026-10 | [-](-) |

#### <a id="23-vlm-as-quality-evaluator-perception-and-assessment">2.3 VLM as Quality Evaluator: Perception and Assessment</a>

##### <a id="231-no-reference-quality-assessment">2.3.1 No-Reference Quality Assessment</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/IceClear/CLIP-IQA.svg?style=social&label=Star) <br> [**Exploring CLIP for Assessing the Look and Feel of Images**](https://doi.org/10.1609/aaai.v37i2.25353) <br> | AAAI | 2022-07 | [Github](https://github.com/IceClear/CLIP-IQA) |
| ![Star](https://img.shields.io/github/stars/zwx8981/LIQE.svg?style=social&label=Star) <br> [**Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective**](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Blind_Image_Quality_Assessment_via_Vision-Language_Correspondence_A_Multitask_Learning_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/zwx8981/LIQE) |
| ![Star](https://img.shields.io/github/stars/google-research/google-research.svg?style=social&label=Star) <br> [**VILA: Learning Image Aesthetics from User Comments with Vision-Language Pretraining**](https://openaccess.thecvf.com/content/CVPR2023/html/Ke_VILA_Learning_Image_Aesthetics_From_User_Comments_With_Vision-Language_Pretraining_CVPR_2023_paper.html) <br> | CVPR | 2023-03 | [Github](https://github.com/google-research/google-research/tree/master/vila) |
| ![Star](https://img.shields.io/github/stars/lyh-18/DegAE_DegradationAutoencoder.svg?style=social&label=Star) <br> [**DegAE: A New Pretraining Paradigm for Low-Level Vision**](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_DegAE_A_New_Pretraining_Paradigm_for_Low-Level_Vision_CVPR_2023_paper.html) <br> | CVPR | 2023-06 | [Github](https://github.com/lyh-18/DegAE_DegradationAutoencoder) |
| ![Star](https://img.shields.io/github/stars/XPixelGroup/DepictQA.svg?style=social&label=Star) <br> [**Depicting Beyond Scores: Advancing Image Quality Assessment through Multi-modal Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6356_ECCV_2024_paper.php) <br> | ECCV | 2023-12 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star](https://img.shields.io/github/stars/miccunifi/QualiCLIP.svg?style=social&label=Star) <br> [**Quality-Aware Image-Text Alignment for Opinion-Unaware Image Quality Assessment**](https://arxiv.org/abs/2403.11176) <br> | arXiv | 2024-03 | [Github](https://github.com/miccunifi/QualiCLIP) |
| ![Star](https://img.shields.io/github/stars/XPixelGroup/DepictQA.svg?style=social&label=Star) <br> [**Enhancing Descriptive Image Quality Assessment With a Large-Scale Multi-Modal Dataset**](https://doi.org/10.1109/tip.2025.3639998) <br> | TIP | 2024-05 | [Github](https://github.com/XPixelGroup/DepictQA) |
| ![Star](https://img.shields.io/github/stars/zht8506/UniQA.svg?style=social&label=Star) <br> [**UniQA: Unified Vision-Language Pre-training for Image Quality and Aesthetic Assessment**](https://arxiv.org/abs/2406.01069) <br> | arXiv | 2024-06 | [Github](https://github.com/zht8506/UniQA) |
| ![Star](https://img.shields.io/github/stars/wzczc/CLIP-AGIQA.svg?style=social&label=Star) <br> [**CLIP-AGIQA: Boosting the Performance of AI-Generated Image Quality Assessment with CLIP**](https://arxiv.org/abs/2408.15098) <br> | ICPR | 2024-08 | [Github](https://github.com/wzczc/CLIP-AGIQA) |
| ![Star](https://img.shields.io/github/stars/House-yuyu/Perceive-IR.svg?style=social&label=Star) <br> [**Perceive-IR: Learning to Perceive Degradation Better for All-in-One Image Restoration**](https://doi.org/10.1109/tip.2025.3566300) <br> | TIP | 2024-08 | [Github](https://github.com/House-yuyu/Perceive-IR) |
| ![Star](https://img.shields.io/github/stars/Kai-Liu001/Dog-IQA.svg?style=social&label=Star) <br> [**Dog-IQA: Standard-guided Zero-shot MLLM for Mix-grained Image Quality Assessment**](https://arxiv.org/abs/2410.02505) <br> | arXiv | 2024-10 | [Github](https://github.com/Kai-Liu001/Dog-IQA) |
| ![Star](https://img.shields.io/github/stars/tonyckc/P2-LLM-code.svg?style=social&label=Star) <br> [**Large Language Models for Lossless Image Compression: Next-Pixel Prediction in Language Space is All You Need**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119033) <br> | NeurIPS | 2024-11 | [Github](https://github.com/tonyckc/P2-LLM-code) |
| ![Star](https://img.shields.io/github/stars/SPEEDSRER/Image-Regeneration.svg?style=social&label=Star) <br> [**Image Regeneration: Evaluating Text-to-Image Model via Generating Identical Image with Multimodal Large Language Models**](https://doi.org/10.1609/aaai.v39i6.32651) <br> | AAAI | 2024-11 | [Github](https://github.com/SPEEDSRER/Image-Regeneration) |
| ![Star](https://img.shields.io/github/stars/LowLevelAI/GPP-LLIE.svg?style=social&label=Star) <br> [**Low-Light Image Enhancement via Generative Perceptual Priors**](https://doi.org/10.1609/aaai.v39i10.33168) <br> | AAAI | 2024-12 | [Github](https://github.com/LowLevelAI/GPP-LLIE) |
| ![Star](https://img.shields.io/github/stars/zhiyuanyou/DeQA-Score.svg?style=social&label=Star) <br> [**Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution**](https://openaccess.thecvf.com/content/CVPR2025/html/You_Teaching_Large_Language_Models_to_Regress_Accurate_Image_Quality_Scores_CVPR_2025_paper.html) <br> | CVPR | 2025-01 | [Github](https://github.com/zhiyuanyou/DeQA-Score) |
| ![Star](https://img.shields.io/github/stars/JunFu1995/CLIP-DQA.svg?style=social&label=Star) <br> [**CLIP-DQA: Blindly Evaluating Dehazed Images from Global and Local Perspectives Using CLIP**](https://arxiv.org/abs/2502.01707) <br> | ISCAS | 2025-02 | [Github](https://github.com/JunFu1995/CLIP-DQA) |
| [**DVLTA-VQA: Decoupled Vision-Language Modeling with Text-Guided Adaptation for Blind Video Quality Assessment**](https://doi.org/10.1109/tcsvt.2026.3657415) <br> | TCSVT | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/yeppp27/Q-Adapt.svg?style=social&label=Star) <br> [**Q-Adapt: Adapting LMM for Visual Quality Assessment with Progressive Instruction Tuning**](https://arxiv.org/abs/2504.01655) <br> | arXiv | 2025-04 | [Github](https://github.com/yeppp27/Q-Adapt) |
| ![Star](https://img.shields.io/github/stars/apple/ml-gie-bench.svg?style=social&label=Star) <br> [**GIE-Bench: Towards Grounded Evaluation for Text-Guided Image Editing**](https://arxiv.org/abs/2505.11493) <br> | arXiv | 2025-05 | [Github](https://github.com/apple/ml-gie-bench) |
| ![Star](https://img.shields.io/github/stars/PKU-YuanGroup/ImgEdit.svg?style=social&label=Star) <br> [**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://neurips.cc/virtual/2025/loc/san-diego/poster/121410) <br> | NeurIPS | 2025-05 | [Github](https://github.com/PKU-YuanGroup/ImgEdit) |
| ![Star](https://img.shields.io/github/stars/aimagelab/DICE.svg?style=social&label=Star) <br> [**What Changed? Detecting and Evaluating Instruction-Guided Image Edits with Multimodal Large Language Models**](https://openaccess.thecvf.com/content/ICCV2025/html/Baraldi_What_Changed_Detecting_and_Evaluating_Instruction-Guided_Image_Edits_with_Multimodal_ICCV_2025_paper.html) <br> | ICCV | 2025-05 | [Github](https://github.com/aimagelab/DICE) |
| [**BPCLIP: A Bottom-up Image Quality Assessment from Distortion to Semantics Based on CLIP**](https://arxiv.org/abs/2506.17969) <br> | ICME | 2025-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/vivoCameraResearch/Q-Ponder.svg?style=social&label=Star) <br> [**Q-Ponder: A Unified Training Pipeline for Reasoning-based Visual Quality Assessment**](https://arxiv.org/abs/2506.05384) <br> | arXiv | 2025-06 | [Github](https://github.com/vivoCameraResearch/Q-Ponder) |
| [**Leveraging Vision-Language Models to Select Trustworthy Super-Resolution Samples Generated by Diffusion Models**](https://doi.org/10.1109/tcsvt.2025.3585092) <br> | TCSVT | 2025-06 | [-](-) |
| [**VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning**](https://doi.org/10.1609/aaai.v40i15.38285) <br> | AAAI | 2025-06 | [Github](https://github.com/xuanyuzhang21/VQ-Insight) |
| [**DehazeMamba: large multi-modal model guided single image dehazing via mamba**](https://doi.org/10.1007/s44267-025-00083-0) <br> | VisIntell | 2025-07 | [-](-) |
| [**Hallucination Score: Towards Mitigating Hallucinations in Generative Image Super-Resolution**](https://arxiv.org/abs/2507.14367) <br> | arXiv | 2025-07 | [-](-) |
| [**Q-CLIP: Unleashing the Power of Vision-Language Models for Video Quality Assessment through Unified Cross-Modal Adaptation**](https://proceedings.mlr.press/v306/mi26c.html) <br> | ICML | 2025-08 | [Github](https://github.com/xiao-mi-d/Q-CLIP) |
| ![Star](https://img.shields.io/github/stars/sxfly99/FGResQ.svg?style=social&label=Star) <br> [**Fine-grained Image Quality Assessment for Perceptual Image Restoration**](https://doi.org/10.1609/aaai.v40i11.37846) <br> | AAAI | 2025-08 | [Github](https://github.com/sxfly99/FGResQ) |
| ![Star](https://img.shields.io/github/stars/jzhws/VisualQualityAssessment-RL-Trainer.svg?style=social&label=Star) <br> [**Refine-IQA: Multi-Stage Reinforcement Finetuning for Perceptual Image Quality Assessment**](https://doi.org/10.1609/aaai.v40i27.39387) <br> | AAAI | 2025-08 | [Github](https://github.com/jzhws/VisualQualityAssessment-RL-Trainer) |
| [**Segmenting and Understanding: Region-aware Semantic Attention for Fine-grained Image Quality Assessment with Large Language Models**](https://arxiv.org/abs/2508.07818) <br> | arXiv | 2025-08 | [-](-) |
| [**AgenticIQA: An Agentic Framework for Adaptive and Interpretable Image Quality Assessment**](https://arxiv.org/abs/2509.26006) <br> | arXiv | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/xauat-liushipeng/D2S.svg?style=social&label=Star) <br> [**Describe-to-Score: A text-guided framework for image complexity assessment**](https://doi.org/10.1016/j.patcog.2026.114549) <br> | PR | 2025-09 | [Github](https://github.com/xauat-liushipeng/D2S) |
| ![Star](https://img.shields.io/github/stars/yahya-ben/mplug2-vp-for-nriqa.svg?style=social&label=Star) <br> [**Parameter-Efficient Adaptation of mPLUG-Owl2 via Pixel-Level Visual Prompts for NR-IQA**](https://arxiv.org/abs/2509.03494) <br> | arXiv | 2025-09 | [Github](https://github.com/yahya-ben/mplug2-vp-for-nriqa) |
| [**Revisiting Vision–Language Foundations for No-Reference Image Quality Assessment**](https://openaccess.thecvf.com/content/WACV2026/html/Yadav_Revisiting_Vision-Language_Foundations_for_No-Reference_Image_Quality_Assessment_WACV_2026_paper.html) <br> | WACV | 2025-09 | [Github](https://github.com/drkkgy/NR_IQA_AGM) |
| ![Star](https://img.shields.io/github/stars/prazmara/defog-detection-benchmark.svg?style=social&label=Star) <br> [**From Filters to VLMs: Benchmarking Defogging Methods through Object Detection and Segmentation Performance**](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/html/Aryashad_From_Filters_to_VLMs_Benchmarking_Defogging_Methods_through_Object_Detection_WACVW_2026_paper.html) <br> | WACVW | 2025-10 | [Github](https://github.com/prazmara/defog-detection-benchmark) |
| ![Star](https://img.shields.io/github/stars/2kxx/Q-Scorer.svg?style=social&label=Star) <br> [**Revisiting MLLM Based Image Quality Assessment: Errors and Remedy**](https://arxiv.org/abs/2511.07812) <br> | AAAI | 2025-11 | [Github](https://github.com/2kxx/Q-Scorer) |
| ![Star](https://img.shields.io/github/stars/House-yuyu/ClearAIR.svg?style=social&label=Star) <br> [**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**](https://doi.org/10.1609/aaai.v40i15.38284) <br> | AAAI | 2026-01 | [Github](https://github.com/House-yuyu/ClearAIR) |
| [**Enhancing Image Quality Assessment Ability of LMMs via Retrieval-Augmented Generation**](https://doi.org/10.1109/ICME66108.2026.11790775) <br> | ICME | 2026-01 | [Github](https://github.com/ZedFu/IQARAG) |
| [**QualiRAG: Retrieval-Augmented Generation for Visual Quality Understanding**](https://arxiv.org/abs/2601.18195) <br> | arXiv | 2026-01 | [Github](https://github.com/clh124/QualiRAG) |
| [**Q-Bench-Portrait: Benchmarking Multimodal Large Language Models on Portrait Image Quality Perception**](https://arxiv.org/abs/2601.18346) <br> | arXiv | 2026-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/michaelliyunhao/VideoAesBench.svg?style=social&label=Star) <br> [**VideoAesBench: Benchmarking the Video Aesthetics Perception Capabilities of Large Multimodal Models**](https://doi.org/10.1145/3767308.3838677) <br> | ACM MM | 2026-01 | [Github](https://github.com/michaelliyunhao/VideoAesBench) |
| [**Q-Hawkeye: Reliable Visual Policy Optimization for Image Quality Assessment**](https://arxiv.org/abs/2601.22920) <br> | arXiv | 2026-01 | [Github](https://github.com/AMAP-ML/Q-Hawkeye) |
| [**ELIQ: A Label-Free Framework for Quality Assessment of Evolving AI-Generated Images**](https://doi.org/10.1109/tcsvt.2026.3734768) <br> | TCSVT | 2026-02 | [-](-) |
| [**Human-Aligned MLLM Judges for Fine-Grained Image Editing Evaluation: A Benchmark, Framework, and Analysis**](https://arxiv.org/abs/2602.13028) <br> | arXiv | 2026-02 | [Github](https://github.com/mllmasajudge-anonymous/MLLM-as-a-Judge) |
| [**Synthetic Image Detection with CLIP: Understanding and Assessing Predictive Cues**](https://doi.org/10.1016/j.array.2026.101222) <br> | Array | 2026-02 | [Github](https://github.com/marco-willi/clip-cues) |
| ![Star](https://img.shields.io/github/stars/ChonghuinanWang/CREval.svg?style=social&label=Star) <br> [**CREval: An Automated Interpretable Evaluation for Creative Image Manipulation under Complex Instructions**](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_CREval_An_Automated_Interpretable_Evaluation_for_Creative_Image_Manipulation_under_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/ChonghuinanWang/CREval) |
| [**Evaluating Image Editing with LLMs: A Comprehensive Benchmark and Intermediate-Layer Probing Approach**](https://doi.org/10.1016/j.displa.2026.103494) <br> | Displays | 2026-03 | [-](-) |
| [**ME-IQA: Memory-Enhanced Image Quality Assessment via Re-Ranking**](https://eccv.ecva.net/virtual/2026/poster/4785) <br> | ECCV | 2026-03 | [-](-) |
| [**Q-Tacit: Image Quality Assessment via Latent Visual Reasoning**](https://arxiv.org/abs/2603.22641) <br> | arXiv | 2026-03 | [Github](https://github.com/YuxuanJJ/Q-Tacit) |
| [**R4-CGQA: Retrieval-based Vision Language Models for Computer Graphics Image Quality Assessment**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_R4-CGQA_Retrieval-based_Vision_Language_Models_for_Computer_Graphics_Image_Quality_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/lizhuangzi/R4-CGQA) |
| [**Evaluating Vision-Language Models for Image Quality Assessment using Psychophysical Data**](https://arxiv.org/abs/2603.24578) <br> | arXiv | 2026-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/shreshthsaini/Beyond8Bits.svg?style=social&label=Star) <br> [**Seeing Beyond 8bits: Subjective and Objective Quality Assessment of HDR-UGC Videos**](https://openaccess.thecvf.com/content/CVPR2026/html/Saini_Seeing_Beyond_8bits_Subjective_and_Objective_Quality_Assessment_of_HDR-UGC_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [Github](https://github.com/shreshthsaini/Beyond8Bits) |
| ![Star](https://img.shields.io/github/stars/AWCXV/EvaNet.svg?style=social&label=Star) <br> [**EvaNet: Towards More Efficient and Consistent Infrared and Visible Image Fusion Assessment**](https://arxiv.org/abs/2604.02896) <br> | TPAMI | 2026-04 | [Github](https://github.com/AWCXV/EvaNet) |
| [**Multi-Granularity Reasoning for Image Quality Assessment via Attribute-Aware Reinforcement Learning to Rank**](https://arxiv.org/abs/2604.09704) <br> | arXiv | 2026-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/narthchin/RAIM-PIQA.svg?style=social&label=Star) <br> [**NTIRE 2026 The 3rd Restore Any Image Model (RAIM) Challenge: Professional Image Quality Assessment (Track 1)**](https://arxiv.org/abs/2604.12512) <br> | CVPRW | 2026-04 | [Github](https://github.com/narthchin/RAIM-PIQA) |
| [**Redefining Quality Criteria and Distance-Aware Score Modeling for Image Editing Assessment**](https://arxiv.org/abs/2604.12175) <br> | arXiv | 2026-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/wesar1/UniEditBench.svg?style=social&label=Star) <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| ![Star](https://img.shields.io/github/stars/wesar1/UniEditBench.svg?style=social&label=Star) <br> [**UniEditBench: A Unified and Cost-Effective Benchmark for Image and Video Editing via Distilled MLLMs**](https://arxiv.org/abs/2604.15871) <br> | arXiv | 2026-04 | [Github](https://github.com/wesar1/UniEditBench) |
| [**Bringing Multimodal Large Language Models to Infrared-Visible Image Fusion Quality Assessment**](https://arxiv.org/abs/2605.06969) <br> | arXiv | 2026-05 | [-](-) |
| ![Star](https://img.shields.io/github/stars/ThEnded32/VLM4FIQA.svg?style=social&label=Star) <br> [**Employing Vision-Language Models for Face Image Quality Assessment**](https://arxiv.org/abs/2605.17489) <br> | FG | 2026-05 | [Github](https://github.com/ThEnded32/VLM4FIQA) |
| [**DAL-PCQA: Enabling Distortion-Level and Language-Driven Reasoning for Point Cloud Quality Assessment**](https://doi.org/10.1109/qomex69967.2026.11618383) <br> | QoMEX | 2026-06 | [Github](https://github.com/swarna96/DAL-PCQA) |
| ![Star](https://img.shields.io/github/stars/YMlinfeng/MST-CLIPIQA.svg?style=social&label=Star) <br> [**Decoupling Semantics from Distortions: Multi-Scale Two-Stream Vision-Language Alignment for AI-Generated Image Quality Assessment**](https://doi.org/10.1109/ICME66108.2026.11790760) <br> | ICME | 2026-06 | [Github](https://github.com/YMlinfeng/MST-CLIPIQA) |
| ![Star](https://img.shields.io/github/stars/sunwei925/LEIQ-Assessor.svg?style=social&label=Star) <br> [**LEIQ-Assessor: Multi-dimensional Quality Assessment of Low-light Enhanced Images via Multi-task Learning**](https://doi.org/10.1109/qomex69967.2026.11618385) <br> | QoMEX | 2026-06 | [Github](https://github.com/sunwei925/LEIQ-Assessor) |
| ![Star](https://img.shields.io/github/stars/MediaX-SJTU/LL-Bench.svg?style=social&label=Star) <br> [**LL-Bench: Rethinking Low-Level Vision Evaluation in the Era of Large-Scale Generative Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139208) <br> | NeurIPS | 2026-06 | [Github](https://github.com/MediaX-SJTU/LL-Bench) |
| ![Star](https://img.shields.io/github/stars/narthchin/Tool-IQA.svg?style=social&label=Star) <br> [**Tool-IQA: Augmenting Image Quality Assessment with Simple Tools**](https://neurips.cc/virtual/2026/loc/sydney/poster/154321) <br> | NeurIPS | 2026-06 | [Github](https://github.com/narthchin/Tool-IQA) |
| [**Learning Where to Look and How to Judge: Resolution-agnostic Image Quality Assessment with Quality-aware Saliency**](https://arxiv.org/abs/2608.01730) <br> | CVPR | 2026-06 | [-](-) |
| [**Parameter-Efficient Adaptation of a Multi-Stream Vision-Language Framework for Blind Image Quality Assessment**](https://arxiv.org/abs/2606.02002) <br> | arXiv | 2026-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/sunwei925/DroneIQA-VLE.svg?style=social&label=Star) <br> [**DroneIQA-VLE: Multi-Task Drone Image Quality Assessment via Vision-Language Ensemble**](https://arxiv.org/abs/2607.00416) <br> | arXiv | 2026-07 | [Github](https://github.com/sunwei925/DroneIQA-VLE) |
| ![Star](https://img.shields.io/github/stars/zibuyu-02/IQA-T1.svg?style=social&label=Star) <br> [**IQA-T1: Tool-based Visual Evidence Reasoning for Image Quality Assessment**](https://eccv.ecva.net/virtual/2026/poster/4383) <br> | ECCV | 2026-07 | [Github](https://github.com/zibuyu-02/IQA-T1) |
| [**Scientific Image Quality Assessment via Multi-modal Retrieval-Augmented Generation**](https://arxiv.org/abs/2609.19634) <br> | ICMEW | 2026-07 | [-](-) |
| [**Bridging the Perceptual Gap: Residual-Enhanced Downscaling and Manifold-Aware Perception Alignment Adaptation for NR-IQA**](https://arxiv.org/abs/2609.16664) <br> | ICML | 2026-07 | [-](-) |
| ![Star](https://img.shields.io/github/stars/jzhws/LLaVA-Assessor.svg?style=social&label=Star) <br> [**LLaVA-Assessor: Building the Foundation LMM For Visual Quality Assessment**](https://arxiv.org/abs/2609.26205) <br> | arXiv | 2026-08 | [Github](https://github.com/jzhws/LLaVA-Assessor) |
| ![Star](https://img.shields.io/github/stars/LQAMEI/ACL-IQA.svg?style=social&label=Star) <br> [**Bridging Adversarial and Collaborative Learning for AI-Generated Image Quality Assessment**](https://arxiv.org/abs/2608.24372) <br> | TIP | 2026-08 | [Github](https://github.com/LQAMEI/ACL-IQA) |
| ![Star](https://img.shields.io/github/stars/RobinY99/MR-IQA-2.svg?style=social&label=Star) <br> [**MR-IQA-2: Faithful Image Quality Reflection via Fine-Grained Credit Assignment**](https://arxiv.org/abs/2608.18579) <br> | arXiv | 2026-08 | [Github](https://github.com/RobinY99/MR-IQA-2) |
| [**From Glance to Scrutiny: Progressive Distortion Reasoning for Fine-Grained Image Quality Assessment**](https://arxiv.org/abs/2609.08316) <br> | arXiv | 2026-09 | [-](-) |
| [**An Evolutionary Agentic Approach for Open-ended Image Quality Perception**](https://arxiv.org/abs/2609.22942) <br> | arXiv | 2026-09 | [-](-) |
| [**VGIQA: Fine-Grained Image Quality Assessment with Visual Grounding Rewards**](https://arxiv.org/abs/2610.37186) <br> | arXiv | 2026-10 | [-](-) |
| [**HIFC-IQA: Train-Free Cross-Domain Image Quality Assessment via Dual-Process Cognition**](https://neurips.cc/virtual/2026/poster/149761) <br> | NeurIPS | 2026-11 | [-](-) |
| [**Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit**](https://arxiv.org/abs/2611.22564) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="232-semantic-consistency-loss">2.3.2 Semantic Consistency Loss</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/ChenzhaoNju/CCLGAN.svg?style=social&label=Star) <br> [**Cycle Contrastive Adversarial Learning for Unsupervised image Deraining**](https://arxiv.org/abs/2407.11750) <br> | arXiv | 2024-07 | [Github](https://github.com/ChenzhaoNju/CCLGAN) |
| ![Star](https://img.shields.io/github/stars/hey-it-s-me/CoRPLE.svg?style=social&label=Star) <br> [**Contourlet Residual for Prompt Learning Enhanced Infrared Image Super-Resolution**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/391_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/hey-it-s-me/CoRPLE) |
| [**Unveiling the Underwater World: CLIP Perception Model-Guided Underwater Image Enhancement**](https://doi.org/10.1016/j.patcog.2025.111395) <br> | PR | 2025-04 | [Github](https://github.com/Ave001025/UIE_CLIP) |
| [**Underwater Diffusion Attention Network with Contrastive Language-Image Joint Learning for Underwater Image Enhancement**](https://doi.org/10.1016/j.patcog.2026.113573) <br> | PR | 2025-05 | [Github](https://github.com/BRAIN-Lab-AI/UDAN-CLIP) |
| [**One-Step Diffusion-based Real-World Image Super-Resolution with Visual Perception Distillation**](https://doi.org/10.1016/j.neucom.2026.133066) <br> | Neurocomputing | 2025-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/wangsen99/GEFU.svg?style=social&label=Star) <br> [**From Enhancement to Understanding: Build a Generalized Bridge for Low-light Vision via Semantically Consistent Unsupervised Fine-tuning**](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_From_Enhancement_to_Understanding_Build_a_Generalized_Bridge_for_Low-light_ICCV_2025_paper.html) <br> | ICCV | 2025-07 | [Github](https://github.com/wangsen99/GEFU) |
| [**WeatherCycle: Unpaired Multi-Weather Restoration via Color Space Decoupled Cycle Learning**](https://doi.org/10.1109/tcsvt.2026.3651329) <br> | TCSVT | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/nianbai006/SDG.svg?style=social&label=Star) <br> [**Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback**](https://neurips.cc/virtual/2026/loc/sydney/poster/153460) <br> | NeurIPS | 2026-06 | [Github](https://github.com/nianbai006/SDG) |
| [**Language-Assisted Super-Resolution from Real-World Low-Resolution Patches**](https://arxiv.org/abs/2606.31363) <br> | arXiv | 2026-06 | [-](-) |
| [**DARD: Zero-Shot Degradation-Aware Retinex-Guided Diffusion for Low-Light Image Enhancement**](https://arxiv.org/abs/2608.29243) <br> | TCSVT | 2026-08 | [-](-) |
| [**Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion**](https://neurips.cc/virtual/2026/poster/150788) <br> | NeurIPS | 2026-09 | [-](-) |
| [**TDD: Target-Discrepancy Distillation for Underwater Image Enhancement**](https://arxiv.org/abs/2611.32467) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="233-feedback-loops">2.3.3 Feedback Loops</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/Troivyn/HazeCLIP.svg?style=social&label=Star) <br> [**HazeCLIP: Towards Language Guided Real-World Image Dehazing**](https://arxiv.org/abs/2407.13719) <br> | ICASSP | 2024-07 | [Github](https://github.com/Troivyn/HazeCLIP) |
| ![Star](https://img.shields.io/github/stars/jiaqixuac/WResVLM.svg?style=social&label=Star) <br> [**Towards Real-World Adverse Weather Image Restoration: Enhancing Clearness and Semantics with Vision-Language Models**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2698_ECCV_2024_paper.php) <br> | ECCV | 2024-09 | [Github](https://github.com/jiaqixuac/WResVLM) |
| [**DSPO: Direct Semantic Preference Optimization for Real-World Image Super-Resolution**](https://doi.org/10.1145/3767308.3835421) <br> | ACM MM | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/alexlai2860/SnowMaster.svg?style=social&label=Star) <br> [**SnowMaster: Comprehensive Real-world Image Desnowing via MLLM with Multi-Model Feedback Optimization**](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_SnowMaster_Comprehensive_Real-world_Image_Desnowing_via_MLLM_with_Multi-Model_Feedback_CVPR_2025_paper.html) <br> | CVPR | 2025-06 | [Github](https://github.com/alexlai2860/SnowMaster) |
| ![Star](https://img.shields.io/github/stars/TIGER-AI-Lab/EditReward.svg?style=social&label=Star) <br> [**EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4d68af3056842229f8b356d686aec914-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TIGER-AI-Lab/EditReward) |
| [**Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/bytedance/EvoQuality) |
| [**Learning an Image Editing Model without Image Editing Pairs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b4995cbd0b7f6a1a366ee65f9c4b02ac-Abstract-Conference.html) <br> | ICLR | 2025-10 | [Github](https://github.com/nupurkmr9/npedit) |
| ![Star](https://img.shields.io/github/stars/lbc12345/TTPO.svg?style=social&label=Star) <br> [**Test-Time Preference Optimization for Image Restoration**](https://arxiv.org/abs/2511.19169) <br> | AAAI | 2025-11 | [Github](https://github.com/lbc12345/TTPO) |
| ![Star](https://img.shields.io/github/stars/apple/ml-unigen.svg?style=social&label=Star) <br> [**UniGen-1.5: Enhancing Image Generation and Editing through Reward Unification in Reinforcement Learning**](https://openaccess.thecvf.com/content/CVPR2026/html/Tian_UniGen-1.5_Enhancing_Image_Generation_and_Editing_through_Reward_Unification_in_CVPR_2026_paper.html) <br> | CVPR | 2025-11 | [Github](https://github.com/apple/ml-unigen) |
| ![Star](https://img.shields.io/github/stars/lwq20020127/UARE.svg?style=social&label=Star) <br> [**UARE: A Unified Vision-Language Model for Image Quality Assessment, Restoration, and Enhancement**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_UARE_A_Unified_Vision-Language_Model_for_Image_Quality_Assessment_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-12 | [Github](https://github.com/lwq20020127/UARE) |
| [**Restore-R1: Efficient Image Restoration Agents via Reinforcement Learning with Multimodal LLM Perceptual Feedback**](https://openaccess.thecvf.com/content/CVPR2026F/html/Lu_Restore-R1_Efficient_Image_Restoration_Agents_via_Reinforcement_Learning_with_Multimodal_CVPRF_2026_paper.html) <br> | CVPR Findings | 2025-12 | [-](-) |
| [**Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning**](https://doi.org/10.1007/978-3-032-37026-6_34) <br> | ECCV | 2026-01 | [Github](https://github.com/EthanLiang99/Zoom-IQA) |
| ![Star](https://img.shields.io/github/stars/langmanbusi/CoCoEdit.svg?style=social&label=Star) <br> [**CoCoEdit: Content-Consistent Image Editing via Region Regularized Reinforcement Learning**](https://icml.cc/virtual/2026/poster/63440) <br> | ICML | 2026-02 | [Github](https://github.com/langmanbusi/CoCoEdit) |
| ![Star](https://img.shields.io/github/stars/IntMeGroup/EditHF.svg?style=social&label=Star) <br> [**EditHF-1M: A Million-Scale Rich Human Preference Feedback for Image Editing**](https://eccv.ecva.net/virtual/2026/poster/4044) <br> | ECCV | 2026-03 | [Github](https://github.com/IntMeGroup/EditHF) |
| [**HP-Edit: A Human-Preference Post-Training Framework for Image Editing**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_HP-Edit_A_Human-Preference_Post-Training_Framework_for_Image_Editing_CVPR_2026_paper.html) <br> | CVPR | 2026-04 | [-](-) |
| [**Q-DeepSight: Incentivizing Thinking with Images for Image Quality Assessment and Refinement**](https://arxiv.org/abs/2604.16858) <br> | arXiv | 2026-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/PolyU-VCLab/GGT-100K.svg?style=social&label=Star) <br> [**GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration**](https://arxiv.org/abs/2605.31039) <br> | arXiv | 2026-05 | [Github](https://github.com/PolyU-VCLab/GGT-100K) |
| [**Stable-Layers: Fine-Tuning Image Layer Decomposition Models with VLM-Scored Reinforcement Learning**](https://arxiv.org/abs/2605.30257) <br> | arXiv | 2026-05 | [Project](https://stability-ai.github.io/stable-layers.github.io/) |
| ![Star](https://img.shields.io/github/stars/NothingIknow/VLM-CC.svg?style=social&label=Star) <br> [**White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.html) <br> | CVPR | 2026-05 | [Github](https://github.com/NothingIknow/VLM-CC) |
| ![Star](https://img.shields.io/github/stars/shenytzzz/Follow-Your-Preference.svg?style=social&label=Star) <br> [**Follow-Your-Preference++: Rethinking Preference Alignment for Image Inpainting**](https://arxiv.org/abs/2606.03216) <br> | arXiv | 2026-06 | [Github](https://github.com/shenytzzz/Follow-Your-Preference) |
| [**PrismRestore: A Compact Restoration Toolbox for Agentic Image Restoration**](https://arxiv.org/abs/2611.24915) <br> | arXiv | 2026-11 | [-](-) |

#### <a id="24-vlm-as-intelligent-controller-agent-based-frameworks">2.4 VLM as Intelligent Controller: Agent-Based Frameworks</a>

##### <a id="241-motivation-as-intelligent-controller">2.4.1 Motivation as Intelligent Controller</a>

##### <a id="242-tool-usage--orchestration">2.4.2 Tool Usage & Orchestration</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/LLaVA-VL/LLaVA-Interactive-Demo.svg?style=social&label=Star) <br> [**LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing**](http://arxiv.org/abs/2311.00571) <br> | arXiv | 2023-11 | [Github](https://github.com/LLaVA-VL/LLaVA-Interactive-Demo) |
| [**Incorporating Visual Experts to Resolve the Information Loss in Multimodal Large Language Models**](https://doi.org/10.24963/ijcai.2025/123) <br> | IJCAI | 2024-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/TencentARC/BrushNet.svg?style=social&label=Star) <br> [**Image Inpainting Models are Effective Tools for Instruction-guided Image Editing**](https://arxiv.org/abs/2407.13139) <br> | CVPRW | 2024-07 | [Github](https://github.com/TencentARC/BrushNet/tree/main/InstructionGuidedEditing) |
| [**RestoreAgent: Autonomous Image Restoration Agent via Multimodal Large Language Models**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c78f639424b8d89ceb4f2efbb4dfe4f4-Abstract-Conference.html) <br> | NeurIPS | 2024-07 | [-](-) |
| ![Star](https://img.shields.io/github/stars/SkyworkAI/Vitron.svg?style=social&label=Star) <br> [**VITRON: A Unified Pixel-level Vision LLM for Understanding, Generating, Segmenting, Editing**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/68bad5506f0f9eea7ae75f01ae00d5e2-Abstract-Conference.html) <br> | NeurIPS | 2024-10 | [Github](https://github.com/SkyworkAI/Vitron) |
| [**LLMCO4MR: LLMs-Aided Neural Combinatorial Optimization for Ancient Manuscript Restoration from Fragments with Case Studies on Dunhuang**](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9585_ECCV_2024_paper.php) <br> | ECCV | 2024-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/cilabuniba/i-dream-my-painting.svg?style=social&label=Star) <br> [**I Dream My Painting: Connecting MLLMs and Diffusion Models via Prompt Generation for Text-Guided Multi-Mask Inpainting**](https://doi.org/10.1109/wacv61041.2025.00592) <br> | WACV | 2024-11 | [Github](https://github.com/cilabuniba/i-dream-my-painting) |
| ![Star](https://img.shields.io/github/stars/TencentARC/BrushEdit.svg?style=social&label=Star) <br> [**BrushEdit: All-In-One Image Inpainting and Editing**](https://arxiv.org/abs/2412.10316) <br> | NeurIPS | 2024-12 | [Github](https://github.com/TencentARC/BrushEdit) |
| [**Hybrid Agents for Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Hybrid_Agents_for_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2025-03 | [-](-) |
| [**Multi-Agent Image Restoration**](https://doi.org/10.1007/s11263-026-02792-5) | IJCV | 2025-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/LYL1015/JarvisIR.svg?style=social&label=Star) <br> [**JarvisIR: Elevating Autonomous Driving Perception with Intelligent Image Restoration**](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_JarvisIR_Elevating_Autonomous_Driving_Perception_with_Intelligent_Image_Restoration_CVPR_2025_paper.html) <br> | CVPR | 2025-04 | [Github](https://github.com/LYL1015/JarvisIR) |
| [**Q-Agent: Quality-Driven Chain-of-Thought Image Restoration Agent through Robust Multimodal Large Language Model**](https://arxiv.org/abs/2504.07148) <br> | arXiv | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/yuanzhengthu/LLM4UnderwaterRobot.svg?style=social&label=Star) <br> [**LEGO: LLM-enhanced genetic optimization for underwater robot image restoration**](https://doi.org/10.1016/j.patcog.2025.111782) <br> | PR | 2025-05 | [Github](https://github.com/yuanzhengthu/LLM4UnderwaterRobot) |
| [**Light as Deception: GPT-driven Natural Relighting Against Vision-Language Pre-training Models**](https://arxiv.org/abs/2505.24227) <br> | arXiv | 2025-05 | [-](-) |
| ![Star](https://img.shields.io/github/stars/niladridutt/monetGPT.svg?style=social&label=Star) <br> [**MonetGPT: Solving Puzzles Enhances MLLMs' Image Retouching Skills**](https://doi.org/10.1145/3730926) <br> | TOG | 2025-05 | [Github](https://github.com/niladridutt/monetGPT) |
| [**PhotoArtAgent: Intelligent Photo Retouching with Language Model-Based Artist Agents**](https://doi.org/10.1109/cvprf71909.2026.00124) <br> | CVPR Findings | 2025-05 | [-](-) |
| ![Star](https://img.shields.io/github/stars/LYL1015/JarvisArt.svg?style=social&label=Star) <br> [**JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent**](https://neurips.cc/virtual/2025/loc/san-diego/poster/117513) <br> | NeurIPS | 2025-06 | [Github](https://github.com/LYL1015/JarvisArt) |
| ![Star](https://img.shields.io/github/stars/TianyuCodings/EdiVal.svg?style=social&label=Star) <br> [**EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb01ae312268181758299e4ca75837e5-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/TianyuCodings/EdiVal) |
| [**InstructVTON: Optimal Auto-Masking and Natural-Language-Guided Interactive Style Control for Inpainting-Based Virtual Try-On**](https://arxiv.org/abs/2509.20524) <br> | arXiv | 2025-09 | [-](-) |
| [**Prompt-Driven Image Analysis with Multimodal Generative AI: Detection, Segmentation, Inpainting, and Interpretation**](https://arxiv.org/abs/2509.08489) <br> | arXiv | 2025-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/MediaX-SJTU/MoA-VR.svg?style=social&label=Star) <br> [**MoA-VR: A Mixture-of-Agents System Towards All-in-One Video Restoration**](https://arxiv.org/abs/2510.08508) <br> | JSTSP | 2025-10 | [Github](https://github.com/MediaX-SJTU/MoA-VR) |
| ![Star](https://img.shields.io/github/stars/HerzogFL/VisPainter.svg?style=social&label=Star) <br> [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) <br> | arXiv | 2025-10 | [Github](https://github.com/HerzogFL/VisPainter) |
| [**Image-POSER: Reflective RL for Multi-Expert Image Generation and Editing**](https://arxiv.org/abs/2511.11780) <br> | arXiv | 2025-11 | [-](-) |
| [**T2T-VICL: Cross-Task Visual In-Context Learning via Implicit Text-Driven VLMs**](https://arxiv.org/abs/2511.16107) <br> | arXiv | 2025-11 | [Github](https://github.com/ZhangHuixin1103/Task-Transfer-VICL-VLMs) |
| ![Star](https://img.shields.io/github/stars/JIA-Lab-research/RePlan.svg?style=social&label=Star) <br> [**RePlan: Reasoning-guided Region Planning for Complex Instruction-based Image Editing**](https://eccv.ecva.net/virtual/2026/poster/3410) <br> | ECCV | 2025-12 | [Github](https://github.com/JIA-Lab-research/RePlan) |
| [**ForgeryVCR: Visual-Centric Reasoning via Efficient Forensic Tools in MLLMs for Image Forgery Detection and Localization**](https://doi.org/10.1145/3767308.3836185) <br> | ACM MM | 2026-02 | [Project](https://youqiwong.github.io/projects/ForgeryVCR/) |
| [**Interaction-Consistent Object Removal via MLLM-Based Reasoning**](https://arxiv.org/abs/2602.01298) <br> | arXiv | 2026-02 | [Github](https://github.com/TainanKyle/REORM) |
| [**Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)**](https://arxiv.org/abs/2603.16967) <br> | arXiv | 2026-03 | [-](-) |
| [**PaAgent: Portrait-Aware Image Restoration Agent via Subjective-Objective Reinforcement Learning**](https://arxiv.org/abs/2603.17055) <br> | arXiv | 2026-03 | [Project](https://wyjgr.github.io/PaAgent.html) |
| [**TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration**](https://eccv.ecva.net/virtual/2026/poster/5122) <br> | ECCV | 2026-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/plbbl/GenSmoke-GS.svg?style=social&label=Star) <br> [**GenSmoke-GS: A Multi-Stage Method for Novel View Synthesis from Smoke-Degraded Images Using a Generative Model**](https://arxiv.org/abs/2604.03039) <br> | CVPRW | 2026-04 | [Github](https://github.com/plbbl/GenSmoke-GS) |
| [**DiTTo: Scalable Order-aware All-in-One Image Restoration Agent**](https://arxiv.org/abs/2605.30915) <br> | arXiv | 2026-05 | [Project](https://cmlab-korea.github.io/DiTTo/) |
| [**From Plans to Pixels: Learning to Plan and Orchestrate for Open-Ended Image Editing**](https://arxiv.org/abs/2605.15181) <br> | arXiv | 2026-05 | [Project](https://anisundar18.github.io/Plan2Pix.github.io/) |
| ![Star](https://img.shields.io/github/stars/OpenDFM/Image_Edit_Agent.svg?style=social&label=Star) <br> [**IEA: Amateur-Friendly Conversational Image Editing Agent via Three Stages of Multitask Alignment**](https://arxiv.org/abs/2606.08016) <br> | CVPR | 2026-06 | [Github](https://github.com/OpenDFM/Image_Edit_Agent) |
| [**Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution**](https://eccv.ecva.net/virtual/2026/poster/3370) <br> | ECCV | 2026-06 | [-](-) |
| [**HDRAgent: An Agentic Framework for Multi-Exposure HDR Imaging**](https://arxiv.org/abs/2606.09110) <br> | arXiv | 2026-06 | [-](-) |
| [**DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering**](https://arxiv.org/abs/2608.29037) <br> | arXiv | 2026-08 | [-](-) |
| [**PrismGPT: Proxy-Guided Learning for Region-Aware Photo Editing with Self-Synthesized Reasoning**](https://arxiv.org/abs/2609.24768) <br> | ACM MM | 2026-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/PolyU-VCLab/HarnessIR.svg?style=social&label=Star) <br> [**HarnessIR: Harnessing Multimodal Foundation Models for Universal Real-World Image Restoration**](https://arxiv.org/abs/2610.10133) <br> | arXiv | 2026-10 | [Github](https://github.com/PolyU-VCLab/HarnessIR) |
| [**Compression as an Action: Agentic Joint Restoration and Compression for Degraded Images**](https://arxiv.org/abs/2611.39683) <br> | arXiv | 2026-11 | [-](-) |
| [**SIR-Agent: Skill-Augmented Image Restoration Agent with Recursive Self-Improvement**](https://arxiv.org/abs/2611.27285) <br> | arXiv | 2026-11 | [-](-) |
| [**An Agentic Framework for Quality-Aware and Scenario-Adaptive Image Compression**](https://arxiv.org/abs/2611.04960) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="243-iterative-refinement">2.4.3 Iterative Refinement</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Clarity ChatGPT: An Interactive and Adaptive Processing System for Image Restoration and Enhancement**](https://arxiv.org/abs/2311.11695) <br> | arXiv | 2023-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Sealical/anywhere-multi-agent.svg?style=social&label=Star) <br> [**Anywhere: A Multi-Agent Framework for User-Guided, Reliable, and Diverse Foreground-Conditioned Image Generation**](https://doi.org/10.1609/aaai.v39i7.32797) <br> | AAAI | 2024-04 | [Github](https://github.com/Sealical/anywhere-multi-agent) |
| [**EditScribe: Non-Visual Image Editing with Natural Language Verification Loops**](https://doi.org/10.1145/3663548.3675599) <br> | ASSETS | 2024-08 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Kaiwen-Zhu/AgenticIR.svg?style=social&label=Star) <br> [**An Intelligent Agentic System for Complex Image Restoration Problems**](https://proceedings.iclr.cc/paper_files/paper/2025/hash/921ac785fa9edc73cacaf2664f43d234-Abstract-Conference.html) <br> | ICLR | 2024-10 | [Github](https://github.com/Kaiwen-Zhu/AgenticIR) |
| [**CURVE: CLIP-Utilized Reinforcement Learning for Visual Image Enhancement via Simple Image Processing**](https://arxiv.org/abs/2505.23102) <br> | ICIP | 2025-05 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Junboooo/RealSR-R1.svg?style=social&label=Star) <br> [**RealSR-R1: Reinforcement Learning for Real-World Image Super-Resolution with Vision-Language Chain-of-Thought**](https://arxiv.org/abs/2506.16796) <br> | arXiv | 2025-06 | [Github](https://github.com/Junboooo/RealSR-R1) |
| ![Star](https://img.shields.io/github/stars/taco-group/4KAgent.svg?style=social&label=Star) <br> [**4KAgent: Agentic Any Image to 4K Super-Resolution**](https://neurips.cc/virtual/2025/loc/san-diego/poster/118816) <br> | NeurIPS | 2025-07 | [Github](https://github.com/taco-group/4KAgent) |
| ![Star](https://img.shields.io/github/stars/zhentao-zou/MURE.svg?style=social&label=Star) <br> [**Beyond Textual CoT: Interleaved Text-Image Chains with Deep Confidence Reasoning for Image Editing**](https://link.springer.com/chapter/10.1007/978-3-032-37235-2_17) <br> | ECCV | 2025-10 | [Github](https://github.com/zhentao-zou/MURE) |
| [**Dynamic VLM-Guided Negative Prompting for Diffusion Models**](https://arxiv.org/abs/2510.26052) <br> | NeurIPS | 2025-10 | [Github](https://github.com/KAIST-AILab/VL-DNP) |
| ![Star](https://img.shields.io/github/stars/HerzogFL/VisPainter.svg?style=social&label=Star) <br> [**From Pixels to Paths: A Multi-Agent Framework for Editable Scientific Illustration**](https://arxiv.org/abs/2510.27452) <br> | arXiv | 2025-10 | [Github](https://github.com/HerzogFL/VisPainter) |
| [**Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing**](https://neurips.cc/virtual/2026/loc/sydney/poster/150587) <br> | NeurIPS | 2026-01 | [-](-) |
| [**Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Restore_Assess_Repeat_A_Unified_Framework_for_Iterative_Image_Restoration_CVPR_2026_paper.html) <br> | CVPR | 2026-03 | [-](-) |
| [**Making Image Editing Easier via Adaptive Task Reformulation with Agentic Executions**](https://arxiv.org/abs/2604.15917) <br> | arXiv | 2026-04 | [Github](https://github.com/KlingAIResearch/ATR) |
| ![Star](https://img.shields.io/github/stars/IntMeGroup/EditRefiner.svg?style=social&label=Star) <br> [**EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement**](https://arxiv.org/abs/2605.07457) <br> | NeurIPS | 2026-05 | [Github](https://github.com/IntMeGroup/EditRefiner) |
| [**Causal-AgentIR: Self-Evolving Causal Memory for Adaptive Image Restoration Agents**](https://arxiv.org/abs/2607.21125) <br> | arXiv | 2026-07 | [-](-) |
| [**Domain-Grounded Candidate Selection for Agentic Image Editing: A Shadow Removal Case**](https://arxiv.org/abs/2608.06075) <br> | arXiv | 2026-08 | [-](-) |
| [**SkillIR: Evolving Scene-Aware Skills for Agentic Image Restoration**](https://arxiv.org/abs/2609.21468) <br> | arXiv | 2026-09 | [-](-) |
| [**BluePixel: Toward Native 4K Agentic Image Editing**](https://arxiv.org/abs/2610.19882) <br> | arXiv | 2026-10 | [Github](https://github.com/vivo/BluePixel) |
| [**RegionAgent: Two-Stage Preference Optimization for Regional Image Restoration**](https://arxiv.org/abs/2611.26179) <br> | arXiv | 2026-11 | [-](-) |

---

### <a id="3-extended-applications">3. Extended Applications</a>

#### <a id="31-medical-image-processing">3.1 Medical Image Processing</a>

##### <a id="311-biomedical-vlms">3.1.1 Biomedical VLMs</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/FreedomIntelligence/HuatuoGPT-Vision.svg?style=social&label=Star) <br> [**HuatuoGPT-Vision: Towards Injecting Medical Visual Knowledge into Multimodal LLMs at Scale**](https://arxiv.org/abs/2406.19280) <br> | EMNLP | 2024-06 | [Github](https://github.com/FreedomIntelligence/HuatuoGPT-Vision) |
| ![Star](https://img.shields.io/github/stars/RyannChenOO/MLeVLM.svg?style=social&label=Star) <br> [**MLeVLM: Improve Multi-level Progressive Capabilities based on Multimodal Large Language Model for Medical Visual Question Answering**](https://aclanthology.org/2024.findings-acl.296/) <br> | ACL Findings | 2024-08 | [Github](https://github.com/RyannChenOO/MLeVLM) |
| [**PET Image Denoising via Text-Guided Diffusion: Integrating Anatomical Priors through Text Prompts**](https://arxiv.org/abs/2502.21260) <br> | arXiv | 2025-02 | [-](-) |
| [**AgentPolyp: Accurate Polyp Segmentation via Image Enhancement Agent**](https://arxiv.org/abs/2504.10978) <br> | SPL | 2025-04 | [-](-) |
| [**Text controllable PET denoising**](https://arxiv.org/abs/2601.20990) <br> | SPIE | 2026-01 | [-](-) |
| [**FluoCLIP: Stain-Aware Focus Quality Assessment in Fluorescence Microscopy**](https://openaccess.thecvf.com/content/CVPR2026/html/Park_FluoCLIP_Stain-Aware_Focus_Quality_Assessment_in_Fluorescence_Microscopy_CVPR_2026_paper.html) <br> | CVPR | 2026-02 | [Project](https://fluoclip.github.io/) |
| [**MedQ-UNI: Toward Unified Medical Image Quality Assessment and Restoration via Vision-Language Modeling**](https://arxiv.org/abs/2603.18465) <br> | arXiv | 2026-03 | [-](-) |
| [**VLM- and LLM-Driven Multi-Agent System for PET Image Denoising**](https://arxiv.org/abs/2608.13791) <br> | arXiv | 2026-08 | [-](-) |

##### <a id="312-ct-and-mri">3.1.2 CT and MRI</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| [**Controllable Text-to-Image Synthesis for Multi-Modality MR Images**](https://openaccess.thecvf.com/content/WACV2024/html/Kim_Controllable_Text-to-Image_Synthesis_for_Multi-Modality_MR_Images_WACV_2024_paper.html) <br> | WACV | 2024-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/hao1635/LEDA.svg?style=social&label=Star) <br> [**Low-dose CT Denoising with Language-engaged Dual-space Alignment**](https://doi.org/10.1109/bibm62325.2024.10822519) <br> | BIBM | 2024-03 | [Github](https://github.com/hao1635/LEDA) |
| [**Dual-Domain CLIP-Assisted Residual Optimization Perception Model for Metal Artifact Reduction**](https://arxiv.org/abs/2408.14342) <br> | TRPMS | 2024-08 | [-](-) |
| [**A-IDE: Agent-Integrated Denoising Experts**](https://arxiv.org/abs/2503.16780) <br> | arXiv | 2025-03 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Zi-YuanYang/SCAN-PhysFed.svg?style=social&label=Star) <br> [**Patient-Level Anatomy Meets Scanning-Level Physics: Personalized Federated Low-Dose CT Denoising Empowered by Large Language Model**](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Patient-Level_Anatomy_Meets_Scanning-Level_Physics_Personalized_Federated_Low-Dose_CT_Denoising_CVPR_2025_paper.html) <br> | CVPR | 2025-03 | [Github](https://github.com/Zi-YuanYang/SCAN-PhysFed) |
| [**TDMF: Text-Guided Denoising and Interactive Medical Image Fusion**](https://doi.org/10.1109/icassp49660.2025.10889309) <br> | ICASSP | 2025-04 | [-](-) |
| [**Taming Stable Diffusion for Computed Tomography Blind Super-Resolution**](https://arxiv.org/abs/2506.11496) <br> | MICCAI WS | 2025-06 | [-](-) |
| ![Star](https://img.shields.io/github/stars/hao1635/LangMamba.svg?style=social&label=Star) <br> [**LangMamba: A Language-driven Mamba Framework for Low-dose CT Denoising with Vision-language Models**](https://arxiv.org/abs/2507.06140) <br> | TRPMS | 2025-07 | [Github](https://github.com/hao1635/LangMamba) |
| ![Star](https://img.shields.io/github/stars/itu-biai/medsiglip_ldct_iqa.svg?style=social&label=Star) <br> [**Prompt-Conditioned FiLM and Multi-Scale Fusion on MedSigLIP for Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2511.12256) <br> | arXiv | 2025-11 | [Github](https://github.com/itu-biai/medsiglip_ldct_iqa) |
| [**Vision–Language Controlled Deep Unfolding for Joint Medical Image Restoration and Segmentation**](https://arxiv.org/abs/2601.23103) <br> | arXiv | 2026-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/yousranb/CT-DEGRADBENCH.svg?style=social&label=Star) <br> [**CT-DegradBench: A Physics-Informed Benchmark for CT Degradation Detection and Severity Estimation**](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Taifour_CT-DegradBench_A_Physics-Informed_Benchmark_for_CT_Degradation_Detection_and_Severity_CVPRW_2026_paper.html) <br> | CVPRW | 2026-05 | [Github](https://github.com/yousranb/CT-DEGRADBENCH) |
| [**Beyond Training from Scratch: Foundation Models for Data-Efficient and Generalizable Cardiac MRI Reconstruction**](https://arxiv.org/abs/2610.08109) <br> | arXiv | 2026-10 | [-](-) |
| ![Star](https://img.shields.io/github/stars/CUHK-AIM-Group/UniField_plusplus.svg?style=social&label=Star) <br> [**UniField++: A Unified Agentic Framework with Loop Reasoning for MRI Field-Strength Enhancement**](https://arxiv.org/abs/2610.22982) <br> | arXiv | 2026-10 | [Github](https://github.com/CUHK-AIM-Group/UniField_plusplus) |
| [**Measure Before You Repair: An Explainable Agent for Blind Restoration of Multi-Artifact 3-D MRI**](https://arxiv.org/abs/2611.03996) <br> | arXiv | 2026-11 | [-](-) |
| [**Measurement-Aware Multimodal LLM for No-Reference Low-Dose CT Quality Assessment**](https://arxiv.org/abs/2611.08754) <br> | arXiv | 2026-11 | [Github](https://github.com/itu-biai/agentic-ct-iqa) |
| [**AgentCT: A Vision-Language Agent for Universal CT Imaging**](https://arxiv.org/abs/2611.11503) <br> | arXiv | 2026-11 | [-](-) |

#### <a id="32-remote-sensing-data-processing">3.2 Remote Sensing Data Processing</a>

##### <a id="321-spatial-domain-tasks">3.2.1 Spatial-domain Tasks</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/allenai/satlas-super-resolution.svg?style=social&label=Star) <br> [**Zooming Out on Zooming In: Advancing Super-Resolution for Remote Sensing**](https://arxiv.org/abs/2311.18082) <br> | arXiv | 2023-11 | [Github](https://github.com/allenai/satlas-super-resolution) |
|[**Large Foundation Model Empowered Discriminative Underwater Image Enhancement**](https://doi.org/10.1109/tgrs.2025.3525962) <br> | TGRS | 2025-01 | [Gitee](https://gitee.com/wanghaoupc/UIE_SAM) |
| [**Semantic-Aware Guidance for Blind Super-Resolution of Remote Sensing Images**](https://doi.org/10.1109/lgrs.2025.3534824) <br> | IEEE Geoscience and Remote Sensing Letters | 2025-01 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Mr-Bamboo/SeG-SR.svg?style=social&label=Star) <br> [**SeG-SR: Integrating Semantic Knowledge into Remote Sensing Image Super-Resolution via Vision-Language Model**](https://doi.org/10.1109/tgrs.2025.3612420) <br> | TGRS | 2025-05 | [Github](https://github.com/Mr-Bamboo/SeG-SR) |
| ![Star](https://img.shields.io/github/stars/Zhong-Chenchen/SenseBench.svg?style=social&label=Star) <br> [**SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models**](https://neurips.cc/virtual/2026/loc/sydney/poster/139610) <br> | NeurIPS | 2026-05 | [Github](https://github.com/Zhong-Chenchen/SenseBench) |
| ![Star](https://img.shields.io/github/stars/zzaiyan/CoRE-UIR.svg?style=social&label=Star) <br> [**CoRE-UIR: Prior-guided common and residual experts for efficient all-in-one remote sensing image restoration**](https://arxiv.org/abs/2607.27898) <br> | ISPRS JPRS | 2026-07 | [Github](https://github.com/zzaiyan/CoRE-UIR) |
| [**EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations**](https://arxiv.org/abs/2610.06196) <br> | arXiv | 2026-10 | [-](-) |
| [**Bridging Low-Level Image Fusion and High-Level Semantic Understanding**](https://arxiv.org/abs/2611.02896) <br> | arXiv | 2026-11 | [-](-) |

##### <a id="322-spectral-domain-tasks">3.2.2 Spectral-domain Tasks</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/chingheng0808/PromptHSI.svg?style=social&label=Star) <br> [**PromptHSI: Universal Hyperspectral Image Restoration with Vision-Language Modulated Frequency Adaptation**](https://doi.org/10.1109/tgrs.2026.3660506) <br> | TGRS | 2024-11 | [Github](https://github.com/chingheng0808/PromptHSI) |
| ![Star](https://img.shields.io/github/stars/Mr-Bamboo/LAVER.svg?style=social&label=Star) <br> [**Leveraging Language-Aligned Visual Knowledge for Remote Sensing Image Spectral Super-Resolution**](https://doi.org/10.1109/whispers65427.2024.10876515) <br> | WHISPERS | 2024-12 | [Github](https://github.com/Mr-Bamboo/LAVER) |
| ![Star](https://img.shields.io/github/stars/ZhehuiWu/MP-HSIR.svg?style=social&label=Star) <br> [**MP-HSIR: A Multi-Prompt Framework for Universal Hyperspectral Image Restoration**](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/ZhehuiWu/MP-HSIR) |
| [**Agentic Multimodal Models for Environmental Hyperspectral Unmixing**](https://arxiv.org/abs/2609.01289) <br> | arXiv | 2026-09 | [-](-) |

#### <a id="33-other-extended-applications">3.3 Other Extended Applications</a>

##### <a id="331-cad">3.3.1 CAD</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/kingnobro/Chat2SVG.svg?style=social&label=Star) <br> [**Chat2SVG: Vector Graphics Generation with Large Language Models and Image Diffusion Models**](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Chat2SVG_Vector_Graphics_Generation_with_Large_Language_Models_and_Image_CVPR_2025_paper.html) <br> | CVPR | 2024-11 | [Github](https://github.com/kingnobro/Chat2SVG) |
| ![Star](https://img.shields.io/github/stars/om-ai-lab/ImageRAG.svg?style=social&label=Star) <br> [**Enhancing Ultrahigh Resolution Remote Sensing Imagery Analysis With ImageRAG: A new framework**](https://doi.org/10.1109/mgrs.2025.3574742) <br> | GRSM | 2024-11 | [Github](https://github.com/om-ai-lab/ImageRAG) |
| [**ChatCAD: An MLLM-Guided Framework for Zero-shot CAD Drawing Restoration**](https://doi.org/10.1109/icassp49660.2025.10890248) <br> | ICASSP | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/mskimS2/GuideCAD.svg?style=social&label=Star) <br> [**GuideCAD: A Lightweight Multimodal Framework for 3D CAD Model Generation via Prefix Embedding**](https://arxiv.org/abs/2606.07024) <br> | IEEE Access | 2025-09 | [Github](https://github.com/mskimS2/GuideCAD) |
| ![Star](https://img.shields.io/github/stars/adamhazimeh/SliDer.svg?style=social&label=Star) <br> [**Semantic Document Derendering: SVG Reconstruction via Vision-Language Modeling**](https://doi.org/10.1609/aaai.v40i6.42464) <br> | AAAI | 2025-11 | [Github](https://github.com/adamhazimeh/SliDer) |
| [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://doi.org/10.1609/aaai.v40i8.37544) <br> | AAAI | 2025-12 | [-](-) |
| [**UniCAD: A Unified Benchmark and Universal Model for Multi-Modal Multi-Task CAD**](https://arxiv.org/abs/2606.05058) <br> | arXiv | 2026-06 | [-](-) |
| [**IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing**](https://aclanthology.org/2026.emnlp-main.1466/) <br> | EMNLP | 2026-06 | [-](-) |
| [**Foundation Models for Automatic CAD Generation**](https://arxiv.org/abs/2607.05573) <br> | arXiv | 2026-07 | [-](-) |
| ![Star](https://img.shields.io/github/stars/AdityaJoglekar/Ortho2CAD.svg?style=social&label=Star) <br> [**Ortho2CAD: 3D CAD generation from orthographic drawings using vision language models**](https://arxiv.org/abs/2607.08891) <br> | arXiv | 2026-07 | [Github](https://github.com/AdityaJoglekar/Ortho2CAD) |
| [**Drawing-Recode: Annotation Grounding for Parametric CAD Code Generation from Raster 2D CAD Drawings**](https://arxiv.org/abs/2607.27558) <br> | arXiv | 2026-07 | [-](-) |
| [**IterCAD: Iterative Program Repair for CAD Code Generation from Orthographic Views**](https://arxiv.org/abs/2608.24020) <br> | ACM MM | 2026-08 | [-](-) |
| [**Hand-drawn sketch to parametric 3D CAD using a multimodal LLM and an intermediate representation**](https://link.springer.com/article/10.1007/s00170-026-19035-z) <br> | IJAMT | 2026-08 | [-](-) |
| [**AgenticCADedit: A Stateful, Tool-Mediated Agentic Approach to Multimodal 3D CAD Editing**](https://arxiv.org/abs/2609.29621) <br> | arXiv | 2026-08 | [-](-) |
| ![Star](https://img.shields.io/github/stars/Cad-Kernel/MIRAGE-CAD.svg?style=social&label=Star) <br> [**MIRAGE-CAD: Construction-Mediated Multimodal Generation of Executable CAD Programs**](https://arxiv.org/abs/2608.28669) <br> | arXiv | 2026-08 | [Github](https://github.com/Cad-Kernel/MIRAGE-CAD) |
| [**A Design-Intent-Preserving Agent Harness for Parametric CAD Modeling**](https://arxiv.org/abs/2609.22688) <br> | arXiv | 2026-09 | [-](-) |
| [**CADFather: Autonomous CAD Reconstruction through Coordinated Tool Use**](https://arxiv.org/abs/2610.09127) <br> | arXiv | 2026-10 | [-](-) |
| [**PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment**](https://arxiv.org/abs/2610.08698) <br> | ACM MM | 2026-10 | [-](-) |
| [**Look Where You Can: Active View Selection for CAD Reconstruction under Occlusion**](https://arxiv.org/abs/2610.11954) <br> | arXiv | 2026-10 | [-](-) |
| [**Composable CAD: Sketch-to-CAD Program Synthesis in Parts**](https://arxiv.org/abs/2611.01165) <br> | arXiv | 2026-10 | [-](-) |
| [**From Static Models to Editable CAD: A Design-Intent-Aware Framework for Reverse Parametrization**](https://arxiv.org/abs/2611.00777) <br> | arXiv | 2026-10 | [-](-) |
| [**From Restoration to Redrawing: Revitalizing Ancient Chinese Characters by SVG Code Generation and Editing**](https://arxiv.org/abs/2611.24084) <br> | arXiv | 2026-11 | [-](-) |
| [**VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification**](https://arxiv.org/abs/2612.02631) <br> | arXiv | 2026-12 | [-](-) |

##### <a id="332-video-processing-tasks">3.3.2 Video Processing Tasks</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/jianzongwu/Language-Driven-Video-Inpainting.svg?style=social&label=Star) <br> [**Towards Language-Driven Video Inpainting via Multimodal Large Language Models**](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Towards_Language-Driven_Video_Inpainting_via_Multimodal_Large_Language_Models_CVPR_2024_paper.html) <br> | CVPR | 2024-01 | [Github](https://github.com/jianzongwu/Language-Driven-Video-Inpainting) |
| [**Triplane-Smoothed Video Dehazing with CLIP-Enhanced Generalization**](https://link.springer.com/article/10.1007/s11263-024-02161-0) <br> | IJCV | 2024-08 | [-](-) |
| [**Universal Video Face Restoration Method Based on Vision-Language Model**](https://proceedings.mlr.press/v260/xu25a.html) <br> | ACML | 2024-09 | [-](-) |
| ![Star](https://img.shields.io/github/stars/hyc2026/StoryTeller.svg?style=social&label=Star) <br> [**StoryTeller: Improving Long Video Description through Global Audio-Visual Character Identification**](https://arxiv.org/abs/2411.07076) <br> | arXiv | 2024-11 | [Github](https://github.com/hyc2026/StoryTeller) |
| [**Toward General-Purpose Video Reconstruction Through Synergy of Grid-Splicing Diffusion and Large Language Models**](https://doi.org/10.1109/tcsvt.2025.3545795) <br> | TCSVT | 2025-03 | [-](-) |
| [**Grounding Degradations in Natural Language for All-In-One Video Restoration**](https://openaccess.thecvf.com/content/WACV2026/html/Janjua_Grounding_Degradations_in_Natural_Language_for_All-In-One_Video_Restoration_WACV_2026_paper.html) <br> | WACV | 2025-07 | [-](-) |
| [**When MLLMs Meet Compression Distortion: A Coding Paradigm Tailored to MLLMs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0cf3e7eefb9d643e93e16ff1d94090a7-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/jmliu206/CoTAM) |
| [**Edit-Your-Interest: Efficient Video Editing via Feature Most-Similar Propagation**](https://www.sciencedirect.com/science/article/pii/S0031320326020777) <br> | PR | 2025-10 | [Github](https://github.com/yiiizuo/Edit-Your-Interest) |
| ![Star](https://img.shields.io/github/stars/tvaranka/ZSVD.svg?style=social&label=Star) <br> [**Zero-Shot Video Deraining with Video Diffusion Models**](https://openaccess.thecvf.com/content/WACV2026/html/Varanka_Zero-Shot_Video_Deraining_with_Video_Diffusion_Models_WACV_2026_paper.html) <br> | WACV | 2025-11 | [Github](https://github.com/tvaranka/ZSVD) |
| ![Star](https://img.shields.io/github/stars/Liuxinyv/ReViSE.svg?style=social&label=Star) <br> [**Towards Reason-Informed Video Editing in Unified Models with Self-Reflective Learning**](https://arxiv.org/abs/2512.09924) <br> | arXiv | 2025-12 | [Github](https://github.com/Liuxinyv/ReViSE) |
| ![Star](https://img.shields.io/github/stars/TomasDelaney/S3-CLIP.svg?style=social&label=Star) <br> [**S3-CLIP: Video Super Resolution for Person-ReID**](https://arxiv.org/abs/2601.08807) <br> | WACV | 2026-01 | [Github](https://github.com/TomasDelaney/S3-CLIP) |
| ![Star](https://img.shields.io/github/stars/otanl/dreamlite-stream.svg?style=social&label=Star) <br> [**Inverting the Streaming-Diffusion Bottleneck: Video-Rate MLLM-Conditioned Edit Diffusion on a Consumer GPU**](https://arxiv.org/abs/2606.05981) <br> | arXiv | 2026-06 | [Github](https://github.com/otanl/dreamlite-stream) |
| ![Star](https://img.shields.io/github/stars/batuhanntosun/RG-FVR.svg?style=social&label=Star) <br> [**RGFVR: Reference-Guided Face Video Restoration with Flow Matching**](https://arxiv.org/abs/2606.16401) <br> | BMVC | 2026-06 | [Github](https://github.com/batuhanntosun/RG-FVR) |
| [**DiffCVE: Diffusion-based Compressed Video Enhancement**](https://arxiv.org/abs/2607.07195) <br> | arXiv | 2026-07 | [-](-) |
| [**Multi-Dimensional Quality Assessment for AI-Generated Human-Centric Videos: Dataset and Model**](https://arxiv.org/abs/2607.16742) <br> | TCSVT | 2026-07 | [-](-) |
| [**CompressedVQA-AEV: Full-Reference and No-Reference Quality Assessment Models for Asymmetric Encoded Videos**](https://arxiv.org/abs/2607.04606) <br> | arXiv | 2026-07 | [-](-) |
| [**OmniVR: Audio-Video Conditional Generation for Archival Footage Restoration**](https://arxiv.org/abs/2608.04224) <br> | arXiv | 2026-08 | [-](-) |
| [**Zero-Shot Video Restoration and Enhancement with Text-to-Image Latent Diffusion Models and Multi-Modal References**](https://arxiv.org/abs/2608.26476) <br> | arXiv | 2026-08 | [-](-) |
| [**CodecArena: Codec Quality Assessment via Visual Reinforcement Learning**](https://arxiv.org/abs/2608.09139) <br> | arXiv | 2026-08 | [-](-) |
| [**AlbumVSR: Identity-Preserving Face Video Super-Resolution from a Personal Photo Album**](https://arxiv.org/abs/2610.39001) <br> | arXiv | 2026-10 | [-](-) |
| [**Explicit Regional Representations For Video Quality Assessment**](https://arxiv.org/abs/2610.36978) <br> | arXiv | 2026-10 | [-](-) |
| [**Beyond Source Prompts: Towards Visually Grounded AI-Generated Video Quality Assessment**](https://arxiv.org/abs/2610.21758) <br> | arXiv | 2026-10 | [Github](https://github.com/lolo123-123/VGCap) |
| [**ViRA: Agentic Recovery for Robust Video Understanding under Corruption**](https://arxiv.org/abs/2611.40115) <br> | arXiv | 2026-11 | [-](-) |
| [**V2VFusion: Text-Controlled Video-to-Video Diffusion for Degradation-Aware Video Fusion**](https://arxiv.org/abs/2611.27063) <br> | NeurIPS | 2026-11 | [Github](https://github.com/ChenDoubleJ/V2VFusion) |


##### <a id="333-3d-processing-tasks">3.3.3 3D Processing Tasks</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/submagr/RIC.svg?style=social&label=Star) <br> [**RIC: Rotate-Inpaint-Complete for Generalizable Scene Reconstruction**](https://arxiv.org/abs/2307.11932) <br> | ICRA | 2023-07 | [Github](https://github.com/submagr/RIC) |
| ![Star](https://img.shields.io/github/stars/facebookresearch/DepthLM_Official.svg?style=social&label=Star) <br> [**DepthLM: Metric Depth From Vision Language Models**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d98405b2aff29aef4b4b92a42559478e-Abstract-Conference.html) <br> | ICLR | 2025-09 | [Github](https://github.com/facebookresearch/DepthLM_Official) |
| ![Star](https://img.shields.io/github/stars/XinyuanHu66/SRSplat_Code.svg?style=social&label=Star) <br> [**SRSplat: Feed-Forward Super-Resolution Gaussian Splatting from Sparse Multi-View Images**](https://doi.org/10.1609/aaai.v40i6.42499) <br> | AAAI | 2025-11 | [Github](https://github.com/XinyuanHu66/SRSplat_Code) |
| [**Training-Free Multi-View Extension of IC-Light for Textual Position-Aware Scene Relighting**](https://arxiv.org/abs/2511.13684) <br> | arXiv | 2025-11 | [-](-) |
| ![Star](https://img.shields.io/github/stars/TAU-VAILab/Lang3D-XL.svg?style=social&label=Star) <br> [**Lang3D-XL: Language Embedded 3D Gaussians for Large-scale Scenes**](https://doi.org/10.1145/3757377.3763973) <br> | SIGGRAPH Asia | 2025-12 | [Github](https://github.com/TAU-VAILab/Lang3D-XL) |
| [**SpatialQ: Understanding 3D Gaussian Splatting Scene Quality via Visual-based MLLM**](https://arxiv.org/abs/2607.26595) <br> | arXiv | 2026-07 | [-](-) |
| [**3DGSI-Assessor: A Large-Scale Dataset and An LMM-based Method for 3D Gaussian Splatting Image Quality Assessment**](https://arxiv.org/abs/2608.03279) <br> | arXiv | 2026-08 | [-](-) |
| [**PCQA-R1: Advancing Generalized 3D Point Cloud Quality Assessment with Reinforcement Learning**](https://arxiv.org/abs/2608.18627) <br> | arXiv | 2026-08 | [-](-) |
| [**3DGS-VBench+ and 3DGSV-Assessor: A Multi-Dimensional Subjective Benchmark and a Reference-Flexible Objective Model for 3D Gaussian Splatting Video Quality Assessment**](https://arxiv.org/abs/2611.04498) <br> | arXiv | 2026-11 | [-](-) |
| [**LIFT: Lifting Language-Controlled Image Fusion to Free-Viewpoint 3D Scenes**](https://arxiv.org/abs/2611.25696) <br> | arXiv | 2026-11 | [-](-) |
| [**Beyond a Single Score: No-reference Multi-dimensional Geometric Quality Assessment of Denoised Point Clouds**](https://arxiv.org/abs/2612.01291) <br> | arXiv | 2026-12 | [-](-) |

---

## <a id="datasets">Datasets</a>

| Task | Dataset | Size | Repo / Download | Description |
|---|---|---:|---|---|
| SR | [DIV2K](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/papers/Agustsson_NTIRE_2017_Challenge_CVPR_2017_paper.pdf) | 900/100 | [Download](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | High-resolution natural images for super-resolution with synthetic degradations. |
| SR | [RealSR](https://arxiv.org/abs/1904.00523) | 595 | [Repo](https://github.com/csjcai/RealSR) | Real-captured paired low-resolution and high-resolution images using focal-length changes. |
| SR | [DRealSR](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123530103.pdf) | 2,507 | [Repo](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution) | Real-world super-resolution pairs collected across indoor and outdoor scenes. |
| LLIE | [LOLv1](https://arxiv.org/abs/1808.04560) | 585/15 | [Download](https://daooshee.github.io/BMVC2018website/) | Paired low-light and normal-light real images for low-light enhancement. |
| LLIE | [MIT-Adobe FiveK](https://people.csail.mit.edu/vladb/photoadjust/photoadjust.pdf) | 25,000 | [Download](https://data.csail.mit.edu/graphics/fivek/) | Expert-retouched photo pairs for illumination and tone related enhancement tasks. |
| LLIE | [LOLv2](https://ieeexplore.ieee.org/document/9371946) | 1,589/200 | [Repo](https://github.com/flyywh/SGM-Low-Light) | Combined real and synthetic paired data for low-light enhancement. |
| Dehaze | [RESIDE](https://arxiv.org/abs/1712.04143) | 13,000/990 | [Repo](https://github.com/Boyiliee/RESIDE-dataset-link) | Dehazing benchmark including synthetic and real-world subsets. |
| Dehaze | [NH-Haze](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w31/Ancuti_NTIRE_2020_NonHomogeneous_Dehazing_Challenge_Report_CVPRW_2020_paper.pdf) | 55 | [Download](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) | Real paired outdoor images with non-homogeneous haze. |
| Dehaze | [Haze-4K](https://dl.acm.org/doi/10.1145/3474085.3475655) | 4,000 | [Repo](https://github.com/liuye123321/DMT-Net) | Synthetic 4K dehazing pairs with auxiliary physical annotations. |
| Inpainting | [CelebA](https://openaccess.thecvf.com/content_iccv_2015/papers/Liu_Deep_Learning_Face_ICCV_2015_paper.pdf) | 200,000 | [Download](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | Large-scale face dataset used for face-centric restoration and inpainting. |
| Inpainting | [CelebA-HQ](https://arxiv.org/abs/1710.10196) | 30,000 | [Repo](https://github.com/willylulu/celeba-hq-modified) | High-quality face images derived from CelebA for high-fidelity restoration. |
| Inpainting, Derain | [MSCOCO](https://arxiv.org/abs/1405.0312) | 328,124 | [Download](https://cocodataset.org/#download) | Large-scale natural images with segmentation annotations for generic restoration and editing. |
| Derain | [Rain100H](https://openaccess.thecvf.com/content_cvpr_2017/papers/Yang_Deep_Joint_Rain_CVPR_2017_paper.pdf) | 1,800/100 | [Download](https://www.icst.pku.edu.cn/struct/Projects/joint_rain_removal.html) | Synthetic heavy-rain streak pairs for supervised deraining. |
| Derain | [RainDrop](https://openaccess.thecvf.com/content_cvpr_2018/papers/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.pdf) | 861/239 | [Repo](https://github.com/rui1996/DeRaindrop) | Real paired images with adherent raindrops for deraining and restoration. |
| Deblur | [GoPro](https://openaccess.thecvf.com/content_cvpr_2017/papers/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.pdf) | 2,103/1,111 | [Download](https://seungjunnah.github.io/Datasets/gopro) | Motion blur benchmark synthesized from high-frame-rate video frames. |
| Deblur | [RealBlur](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123700188.pdf) | 3,758/980 | [Repo](https://github.com/rimchang/RealBlur) | Real paired short-exposure and long-exposure images for motion deblurring. |
| Deblur | [HIDE](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shen_Human-Aware_Motion_Deblurring_ICCV_2019_paper.pdf) | 8,422 | [Repo](https://github.com/joanshen0508/HA_deblur) | Human-centered motion deblurring dataset with complex dynamic motion. |
| CT denoising | [2016 NIH-AAPM-Mayo](https://pubmed.ncbi.nlm.nih.gov/29027235/) | 5,936 | [Download](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | Low-dose CT dataset used for dose reduction and denoising research. |
| CT denoising | [Mayo-2016](https://pubmed.ncbi.nlm.nih.gov/29027235/) | 4,800/1,136 | [Download](https://www.aapm.org/grandchallenge/lowdosect/) | Challenge dataset used for low-dose CT denoising and reconstruction. |
| CT denoising | [Mayo-2020](https://pubmed.ncbi.nlm.nih.gov/29027235/) | 2,400/580 | [Download](https://www.kaggle.com/datasets/tridibjyotidas/mayo-2020-preprocessed/data) | Preprocessed low-dose CT dataset for training and evaluation. |

---

## <a id="related-surveys-recommended">Related Surveys Recommended</a>

|  Title  |   Venue  |   Date   |   Code   |  Note  |
|:--------|:--------:|:--------:|:--------:|:-------|
| ![Star](https://img.shields.io/github/stars/jingyi0000/VLM_survey.svg?style=social&label=Star) <br> [**Vision-Language Models for Vision Tasks: A Survey**](https://arxiv.org/abs/2304.00685) <br> | TPAMI | 2023-04 | [Repo](https://github.com/jingyi0000/VLM_survey) | VLM methodology for vision tasks, including pretraining, transfer learning, distillation, datasets, and benchmarks. |
| ![Star](https://img.shields.io/github/stars/BradyFU/Awesome-Multimodal-Large-Language-Models.svg?style=social&label=Star) <br> [**A Survey on Multimodal Large Language Models**](https://doi.org/10.1093/nsr/nwae403) <br> | NSR | 2023-06 | [Repo](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models) | Core MLLM architectures, training data, instruction tuning, evaluation, and common issues such as hallucination. |
| [**Exploring the Frontier of Vision-Language Models: A Survey of Current Methodologies and Future Directions**](https://arxiv.org/abs/2404.07214) <br> | arXiv | 2024-02 | [-](-) | Broad overview of VLM model families, training paradigms, and benchmarks, with an emphasis on capabilities and limitations. |
| ![Star](https://img.shields.io/github/stars/ChunmingHe/awesome-diffusion-models-in-low-level-vision.svg?style=social&label=Star) <br> [**Diffusion Models in Low-Level Vision: A Survey**](https://doi.org/10.1109/tpami.2025.3545047) <br> | TPAMI | 2024-06 | [Repo](https://github.com/ChunmingHe/awesome-diffusion-models-in-low-level-vision) | Diffusion-based methods for low-level vision, including task formulations, architectures, and training design patterns. |
| ![Star](https://img.shields.io/github/stars/Harbinzzy/All-in-One-Image-Restoration-Survey.svg?style=social&label=Star) <br> [**A Survey on All-in-One Image Restoration: Taxonomy, Evaluation and Future Trends**](https://doi.org/10.1109/tpami.2025.3598132) <br> | TPAMI | 2024-10 | [Repo](https://github.com/Harbinzzy/All-in-One-Image-Restoration-Survey) | All-in-one image restoration models covering multi-task, multi-degradation, unified training, and evaluation protocols. |
| ![Star](https://img.shields.io/github/stars/tamlhp/awesome-instructional-editing.svg?style=social&label=Star) <br> [**Instruction-Guided Editing Controls for Images and Multimedia: A Survey in LLM era**](https://arxiv.org/abs/2411.09955) <br> | arXiv | 2024-11 | [Repo](https://github.com/tamlhp/awesome-instructional-editing) | Instruction-driven image and multimedia editing, covering control types, model families, and evaluation for edit fidelity and consistency. |
| ![Star](https://img.shields.io/github/stars/zli12321/Vision-Language-Models-Overview.svg?style=social&label=Star) <br> [**A Survey of State of the Art Large Vision Language Models: Alignment, Benchmark, Evaluations and Challenges**](https://arxiv.org/abs/2501.02189) <br> | CVPRW | 2025-01 | [Repo](https://github.com/zli12321/Vision-Language-Models-Overview) | LVLM design and evaluation, focusing on alignment, benchmark suites, failure modes, and measurement practices. |
| [**Vision Language Models: A Survey of 26K Papers**](https://arxiv.org/abs/2510.09586) <br> | arXiv | 2025-10 | [-](-) | Trend analysis and taxonomy at scale, summarizing research directions from a large paper collection. |
| [**Vision Encoders in Vision-Language Models: A Survey**](https://jina.ai/vision-encoder-survey.pdf) <br> | Tech Report | 2025-12 | [-](-) | Vision encoder design choices for VLMs, including architecture families, scaling trends, and practical tradeoffs. |
| ![Star](https://img.shields.io/github/stars/MingyuLiu1/Language-Driven-IR-and-IQA.svg?style=social&label=Star) <br> [**Language-Driven Image Restoration and Semantic-Aware Quality Assessment: A Survey**](https://www.preprints.org/manuscript/202603.2366/v1) <br> | Preprints.org | 2026-03 | [Repo](https://github.com/MingyuLiu1/Language-Driven-IR-and-IQA) | A survey of language-guided restoration and semantic-aware image quality assessment. |
| [**The New Frontier of Quality Evaluation for Visual Sensors: A Survey of Large Multimodal Model-Based Methods**](https://www.mdpi.com/1424-8220/26/8/2530) <br> | Sensors | 2026-04 | [-](-) | A survey of large multimodal models for evaluating image and video quality. |
| [**Medical Vision-Language Models: Existing Technologies, Clinical Applications and Future Directions**](https://www.mdpi.com/1424-8220/26/13/3998) <br> | Sensors | 2026-06 | [-](-) | Medical vision–language models, including model design and clinical applications. |
| [**Vision–Language Models in Ultrasound Imaging: A Comprehensive Review**](https://www.mdpi.com/2313-433x/12/10/493) <br> | J. Imaging | 2026-10 | [-](-) | Ultrasound vision-language models, including scan-quality and standard-plane tasks. |
| [**Semantic and Multimodal Approaches to Content Restoration: An Image-Centered Review**](https://www.mdpi.com/1424-8220/26/22/7344) <br> | Sensors | 2026-11 | [-](-) | An image-centered review of semantic and multimodal methods for content restoration. |


---

## <a id="others">Other Awesome VLM Papers</a>

|  Title  |   Venue  |   Date   |   Code   |
|:--------|:--------:|:--------:|:--------:|
| ![Star](https://img.shields.io/github/stars/lllyasviel/ControlNet.svg?style=social&label=Star) <br> [**Adding Conditional Control to Text-to-Image Diffusion Models**](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html) <br> | ICCV | 2023-02 | [Github](https://github.com/lllyasviel/ControlNet) |
| ![Star](https://img.shields.io/github/stars/TaoWangzj/GridFormer.svg?style=social&label=Star) <br> [**GridFormer: Residual Dense Transformer with Grid Structure for Image Restoration in Adverse Weather Conditions**](https://arxiv.org/abs/2305.17863) <br> | IJCV | 2023-05 | [Github](https://github.com/TaoWangzj/GridFormer) |
| ![Star](https://img.shields.io/github/stars/PKU-YuanGroup/Chat-UniVi.svg?style=social&label=Star) <br> [**Chat-UniVi: Unified Visual Representation Empowers Large Language Models with Image and Video Understanding**](https://openaccess.thecvf.com/content/CVPR2024/html/Jin_Chat-UniVi_Unified_Visual_Representation_Empowers_Large_Language_Models_with_Image_CVPR_2024_paper.html) <br> | CVPR | 2023-11 | [Github](https://github.com/PKU-YuanGroup/Chat-UniVi) |
| ![Star](https://img.shields.io/github/stars/xvjiarui/IMProv.svg?style=social&label=Star) <br> [**IMProv: Inpainting-based Multimodal Prompting for Computer Vision Tasks**](http://arxiv.org/abs/2312.01771) <br> | TMLR | 2023-12 | [Github](https://github.com/xvjiarui/IMProv) |
| ![Star](https://img.shields.io/github/stars/xinwei666/MMGenerativeIR.svg?style=social&label=Star) <br> [**Generative Multi-Modal Knowledge Retrieval with Large Language Models**](https://doi.org/10.1609/aaai.v38i17.29837) <br> | AAAI | 2024-01 | [Github](https://github.com/xinwei666/MMGenerativeIR) |
| ![Star](https://img.shields.io/github/stars/ByungKwanLee/CoLLaVO.svg?style=social&label=Star) <br> [**CoLLaVO: Crayon Large Language and Vision mOdel**](https://doi.org/10.18653/v1/2024.findings-acl.66) <br> | ACL Findings | 2024-02 | [Github](https://github.com/ByungKwanLee/CoLLaVO) |
| ![Star](https://img.shields.io/github/stars/liyongqi67/GRACE.svg?style=social&label=Star) <br> [**Generative Cross-Modal Retrieval: Memorizing Images in Multimodal Language Models for Retrieval and Beyond**](https://aclanthology.org/2024.acl-long.639/) <br> | ACL | 2024-02 | [Github](https://github.com/liyongqi67/GRACE) |
| ![Star](https://img.shields.io/github/stars/microsoft/MMCTAgent.svg?style=social&label=Star) <br> [**MMCTAgent: Multi-modal Critical Thinking Agent Framework for Complex Visual Reasoning**](https://arxiv.org/abs/2405.18358) <br> | NeurIPSW | 2024-05 | [Github](https://github.com/microsoft/MMCTAgent) |
| ![Star](https://img.shields.io/github/stars/lxtGH/OMG-Seg.svg?style=social&label=Star) <br> [**OMG-LLaVA: Bridging Image-level, Object-level, Pixel-level Reasoning and Understanding**](https://neurips.cc/virtual/2024/poster/94820) <br> | NeurIPS | 2024-06 | [Github](https://github.com/lxtGH/OMG-Seg) |
| ![Star](https://img.shields.io/github/stars/zhoushen1/MEASNet.svg?style=social&label=Star) <br> [**Multi-Expert Adaptive Selection: Task-Balancing for All-in-One Image Restoration**](https://doi.org/10.1109/tcsvt.2024.3516074) <br> | TCSVT | 2024-07 | [Github](https://github.com/zhoushen1/MEASNet) |
| ![Star](https://img.shields.io/github/stars/anguyen8/vision-llms-are-blind.svg?style=social&label=Star) <br> [**Vision Language Models Are Blind: Failing to Translate Detailed Visual Features into Words**](https://arxiv.org/abs/2407.06581) <br> | ACCV | 2024-07 | [Github](https://github.com/anguyen8/vision-llms-are-blind) |
| ![Star](https://img.shields.io/github/stars/chxy95/GenLV.svg?style=social&label=Star) <br> [**Learning A Low-Level Vision Generalist via Visual Task Prompt**](https://arxiv.org/abs/2408.08601) <br> | ACM MM | 2024-08 | [Github](https://github.com/chxy95/GenLV) |
| [**ForgeryGPT: A Multimodal LLM for Interpretable Image Forgery Detection and Localization**](https://signalprocessingsociety.org/publications-resources/ieee-transactions-image-processing/2026/09/forgerygpt-multimodal-llm-interpretable-image-forgery-detection-and-localization) <br> | TIP | 2024-10 | [-](-) |
| ![Star](https://img.shields.io/github/stars/bigai-ai/QA-Synthesizer.svg?style=social&label=Star) <br> [**On Domain-Adaptive Post-Training for Multimodal Large Language Models**](https://doi.org/10.18653/v1/2025.findings-emnlp.17) <br> | EMNLP Findings | 2024-11 | [Github](https://github.com/bigai-ai/QA-Synthesizer) |
| [**Scene Text Detection in Foggy Weather Utilizing Knowledge Distillation of Diffusion Models**](https://doi.org/10.1109/lsp.2025.3540371) <br> | SPL | 2025-02 | [-](-) |
| ![Star](https://img.shields.io/github/stars/294coder/MMAIF.svg?style=social&label=Star) <br> [**MMAIF: Multi-task and Multi-degradation All-in-One for Image Fusion with Language Guidance**](https://openaccess.thecvf.com/content/ICCV2025/html/Cao_MMAIF_Multi-task_and_Multi-degradation_All-in-One_for_Image_Fusion_with_Language_ICCV_2025_paper.html) <br> | ICCV | 2025-03 | [Github](https://github.com/294coder/MMAIF) |
| ![Star](https://img.shields.io/github/stars/wisper12933/GA-Rollback.svg?style=social&label=Star) <br> [**Generator-Assistant Stepwise Rollback Framework for Large Language Model Agent**](https://doi.org/10.18653/v1/2025.emnlp-main.892) <br> | EMNLP | 2025-03 | [Github](https://github.com/wisper12933/GA-Rollback) |
| [**Why Compress What You Can Generate? When GPT-4o Generation Ushers in Image Compression Fields**](https://arxiv.org/abs/2504.21814) <br> | ICCVW | 2025-04 | [-](-) |
| ![Star](https://img.shields.io/github/stars/HaoZhang1018/OmniFuse.svg?style=social&label=Star) <br> [**OmniFuse: Composite Degradation-Robust Image Fusion with Language-Driven Semantics**](https://doi.org/10.1109/tpami.2025.3568433) <br> | TPAMI | 2025-05 | [Github](https://github.com/HaoZhang1018/OmniFuse) |
| [**Deformable Attentive Visual Enhancement for Referring Segmentation Using Vision-Language Model**](https://doi.org/10.1016/j.neunet.2026.109721) <br> | Neural Networks | 2025-05 | [-](-) |
| [**Vision-Language Model Priors-Driven State Space Model for Infrared-Visible Image Fusion**](https://doi.org/10.1109/lsp.2025.3578250) <br> | SPL | 2025-06 | [-](-) |
| [**UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration**](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html) <br> | CVPR | 2025-07 | [-](-) |
| [**Follow-Your-Instruction: A Comprehensive MLLM Agent for World Data Synthesis**](https://arxiv.org/abs/2508.05580) <br> | arXiv | 2025-08 | [-](-) |
| ![Star](https://img.shields.io/github/stars/sunwoocho/SRDD.svg?style=social&label=Star) <br> [**Dataset Distillation for Super-Resolution without Class Labels and Pre-trained Models**](https://doi.org/10.1109/lsp.2025.3611694) <br> | SPL | 2025-09 | [Github](https://github.com/sunwoocho/SRDD) |
| [**Evaluating Robustness of Vision-Language Models Under Noisy Conditions**](https://doi.org/10.1109/ccwc67433.2026.11393772) <br> | CCWC | 2025-09 | [-](-) |
| [**VLM-Guided Inpainting for Anomaly Detection**](https://doi.org/10.33851/jmis.2025.12.3.87) <br> | Journal of Multimedia Information System | 2025-09 | [-](-) |
| [**Clear Roads, Clear Vision: Advancements in Multi-Weather Restoration for Smart Transportation**](https://doi.org/10.1109/tits.2026.3681601) <br> | TITS | 2025-10 | [Github](https://github.com/ChaudharyUPES/A-comprehensive-review-on-Multi-weather-restoration) |
| ![Star](https://img.shields.io/github/stars/RitAreaSciencePark/physics-informed-stm-restoration.svg?style=social&label=Star) <br> [**Generative Image Restoration and Super-Resolution using Physics-Informed Synthetic Data for Scanning Tunneling Microscopy**](https://arxiv.org/abs/2510.25921) <br> | arXiv | 2025-10 | [Github](https://github.com/RitAreaSciencePark/physics-informed-stm-restoration) |
| [**DiffSeg30k: A Multi-Turn Diffusion Editing Benchmark for Localized AIGC Detection**](https://arxiv.org/abs/2511.19111) <br> | arXiv | 2025-11 | [HuggingFace](https://huggingface.co/datasets/Chaos2629/Diffseg30k) |
| [**FOCA: Frequency-Oriented Cross-Domain Forgery Detection, Localization and Explanation via Multi-Modal Large Language Model**](https://arxiv.org/abs/2602.18880) <br> | ICASSP | 2026-02 | [-](-) |
| [**Universal Anti-forensics Attack against Image Forgery Detection via Multi-modal Guidance**](https://arxiv.org/abs/2602.06530) <br> | arXiv | 2026-02 | [-](-) |
| [**Generalizable Detection of AI Generated Images with Large Models and Fuzzy Decision Tree**](https://doi.org/10.1109/ICME66108.2026.11791909) <br> | ICME | 2026-03 | [-](-) |
| [**When Detectors Forget Forensics: Blocking Semantic Shortcuts for Generalizable AI-Generated Image Detection**](https://arxiv.org/abs/2603.09242) <br> | arXiv | 2026-03 | [-](-) |
| [**Geometric Similarity in VLM Low-Level Vision Representations**](https://arxiv.org/abs/2610.00848) <br> | arXiv | 2026-10 | [-](-) |
| [**Of Chains and Gains: What Reinforcement Learning changes on Reasoning-based Image Quality Assessment**](https://arxiv.org/abs/2610.33203) <br> | arXiv | 2026-10 | [-](-) |
| ![Star](https://img.shields.io/github/stars/dhryougit/Hallucination-Assessment.svg?style=social&label=Star) <br> [**VHA: VQA-based Hallucination Assessment for Generative Image Super-Resolution**](https://arxiv.org/abs/2610.25770) <br> | arXiv | 2026-10 | [Github](https://github.com/dhryougit/Hallucination-Assessment) |
