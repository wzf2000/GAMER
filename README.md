<div align="center">

# Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-b31b1b.svg)](https://arxiv.org/abs/2511.03155)
[![arXiv](https://img.shields.io/badge/arXiv-2511.03155-b31b1b.svg)](https://arxiv.org/abs/2511.03155)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.51-ffcc4d.svg)](https://huggingface.co/docs/transformers)
[![Dataset](https://img.shields.io/badge/Dataset-ShortVideoAD-2ea44f.svg)](./data/ShortVideoAD)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](./LICENSE)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-lightgrey.svg)](#-license--acknowledgements)

**Zhefan Wang**<sup>1\*</sup>, **Siyu Gu**<sup>2†</sup>, **Guokai Yan**<sup>2</sup>, **Jinbei Yu**<sup>2</sup>, **Jingyan Chen**<sup>2</sup>, **Yunhe Guo**<sup>2</sup>, **Peng Jiang**<sup>2</sup>, **Min Zhang**<sup>1†</sup>

<sup>1</sup>Department of Computer Science and Technology, Tsinghua University &nbsp;|&nbsp; <sup>2</sup>Kuaishou Technology  
<sub>\* Work done during an internship at Kuaishou Technology. &nbsp; † Corresponding authors: <code>gusiyu@kuaishou.com</code>, <code>z-m@tsinghua.edu.cn</code> &nbsp;|&nbsp; First author: <code>wzf23@mails.tsinghua.edu.cn</code></sub>

<p>
  <a href="https://arxiv.org/abs/2511.03155"><b>Paper (arXiv)</b></a> &nbsp;·&nbsp;
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-the-seqrec-framework"><b>Framework (SeqRec)</b></a> &nbsp;·&nbsp;
  <a href="#-main-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-datasets--shortvideoad"><b>ShortVideoAD</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-aaai-2027-experiments"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

---

## 🔥 News

- **[2026-12]** Our paper **"Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation"** has been accepted to **AAAI 2027**! The updated camera-ready & extended version is available on [arXiv:2511.03155](https://arxiv.org/abs/2511.03155).
- **[2026-12]** Released the **ShortVideoAD** benchmark (full dataset via Git LFS in [`data/ShortVideoAD`](./data/ShortVideoAD) + zero-LFS quickstart subset in [`data/ShortVideoAD-demo`](./data/ShortVideoAD-demo)).
- **[2026-12]** Released the modular **`SeqRec`** framework supporting both **GAMER** (`Qwen3TemporalHierarchical*`) and 15+ generative, discriminative, and ranking models across single-behavior, multi-behavior, and session-wise multi-behavior regimes (including the CVR/CTR adaptation suite on the [`ranking`](https://github.com/wzf2000/GAMER/tree/ranking) branch).

---

## 📖 Overview

### Abstract

> Industrial recommender systems observe abundant user behaviors, but the *core behavior*—the deepest interaction in the hierarchy and typically the strongest observable signal for the primary recommendation objective—is sparse. Core-behavior-only next-token prediction yields sequences too short for effective interest modeling, whereas incorporating exposure and engagement behaviors enriches temporal evidence but can dilute this objective. The central challenge is therefore to exploit dense behavioral trajectories while prioritizing the core behavior. We view such histories as **temporal-hierarchical**: user interest evolves over time, while behaviors at different engagement depths play unequal roles.
>
> We propose **GAMER**, a decoder-only framework that adopts a **Core-Centric Behavior Modeling** perspective, organizing heterogeneous user behaviors into temporal-hierarchical sequences to support a designated core objective through generative pretraining. GAMER consolidates each local user-item behavior chain into its deepest observed state, termed a *consolidated chain state*, and serializes these states chronologically to preserve temporal coverage and engagement depth. Its **Temporal-Hierarchical Attention (T-Hier Attention)** conditions causal sequence modeling on behavior depth. The resulting pretrained backbone supports **Core-Behavior Item Retrieval**, **Behavior-Conditioned Item Generation**, and **User Response Prediction**. We further construct **ShortVideoAD**, a short-video advertising benchmark with sessionized histories, an explicit behavior hierarchy, and semantic item identifiers. Experiments on ShortVideoAD and public datasets demonstrate the effectiveness and transferability of GAMER. On ShortVideoAD core-behavior item retrieval with semantic IDs, GAMER achieves relative gains of **22.13% in HR@10** and **33.73% in NDCG@10** over MBGen, the strongest baseline. The same pretrained checkpoint also benefits Behavior-Conditioned Item Generation and CVR prediction.

### Motivation: Temporal-Hierarchical Behavior Sequences

<div align="center">
  <img src="./assets/temporal-hierarchical-map.png" alt="Temporal-Hierarchical Behavior Sequence" width="70%" />
  <br />
  <sub><b>Figure 1:</b> Temporal-hierarchical views of multi-behavior histories. Consolidating each local user-item behavior chain (e.g., <i>play → click → conversion</i>) into its deepest observed state preserves both dense temporal coverage and engagement depth without leaking shallower stages of the same chain.</sub>
</div>

### The GAMER Framework

<div align="center">
  <img src="./assets/gamer-overview.png" alt="Overview of the GAMER Framework" width="100%" />
  <br />
  <sub><b>Figure 2:</b> Overview of <b>GAMER</b>: (a) training-time sparse-history sequence augmentation and behavior-item tokenization; (b) replacement-style <b>T-Hier Attention</b> with a fixed soft hierarchy prior and behavior-aware position-routed FFNs trained under full-sequence causal LM; (c) unified adaptation to Core-Behavior Item Retrieval, Behavior-Conditioned Item Generation, and User Response Prediction.</sub>
</div>

### Key Methodological Highlights

- **Consolidated Chain-State Serialization**: Each local user-item chain is collapsed to its deepest observed state $(b^i, v^i)$ and serialized chronologically as $[b^i, z_1(v^i), \ldots, z_M(v^i)]$, preventing autoregressive target leakage from earlier stages of the same chain while preserving long-range interest dynamics.
- **Replacement-Style T-Hier Attention**: Replaces selected middle Transformer layers (layers 2–5 in the 8-layer Qwen3 backbone) without adding extra attention sublayers. Injects per-token behavior-type embeddings into Q/K/V projections, applies a token-wise SiLU gate, and modulates attention logits with a lightweight, frozen **Soft Hierarchy Prior** $r_{\text{soft}}(a, b) = \lambda \min(a - b, 0)$ ($\lambda = 0.05$).
- **Behavior-Aware Position-Routed FFNs**: Deterministically routes behavior marker tokens and each item token position $z_1, \ldots, z_M$ to specialized FFNs while concatenating inherited behavior embeddings to item-token states.
- **Full-Sequence Pretraining & Multi-Task Transfer**: Trained once with user-level causal LM over original + sparse-history augmented views (`factor=4`, preserving all core-behavior events), then directly serves **Core-Behavior Item Retrieval** and **Behavior-Conditioned Item Generation** via behavior prompting, and transfers to **User Response Prediction (CVR / CTR)** with a lightweight linear head.
- **10.5× Faster Pretraining**: On 8 identical GPUs, GAMER trains in an estimated **9.53 hours** versus **100.46 hours** for MBGen on ShortVideoAD.

---

## 🧩 The `SeqRec` Framework

Beyond reproducing GAMER, this repository is engineered as a **general-purpose, modular PyTorch & Hugging Face toolkit (`SeqRec`)** for **Generative, Sequential, Multi-Behavior, and Ranking Recommendation** research.

### Why Build on `SeqRec`?

| Capability | What You Get Out of the Box |
| :--- | :--- |
| **Multi-Paradigm Unified Stack** | Run **Generative Decoder-Only**, **Generative Encoder-Decoder**, **Discriminative Sequential / Multi-Behavior**, **Rule-Based**, and **User Response Prediction (CVR/CTR)** models under one consistent data & evaluation protocol. |
| **Three Behavior Regimes** | Native pipelines for **Single-Behavior** (`train_decoder`), **Multi-Behavior** (`train_MB_decoder`), and **Session-Wise Multi-Behavior** (`train_SMB_decoder`, `train_SMB_rec`) with session-held-out evaluation. |
| **End-to-End Item Tokenization** | Full pipeline from raw item metadata → PLM/LLM semantic embeddings (`SemEmb`) → **RQ-VAE** (with Sinkhorn collision resolution & CF alignment), **RQ-Kmeans**, **Chunked Item IDs (CID)** (zero side-info needed!), **Random IDs (RID)**, or precomputed **SIDs**, paired with **Trie-constrained beam decoding**. |
| **Pluggable Augmentation Engine** | Modular `SequenceAugmentationPolicy` interface supporting random-ratio dropping, time-decay, session-level, dataset-proportion, user-adaptive, target-conditioned, and hybrid multi-view policies. |
| **Hugging Face & Distributed Native** | Built on `transformers` (`from_pretrained`, `Trainer`), `accelerate`, `deepspeed`, `torchrun` DDP auto-scaling, and `wandb`. Override any HF hyperparameter directly on the CLI (`--learning_rate`, `--bf16`, `--deepspeed`, `--debug`). |
| **Registry-Driven Extensibility** | Lazy registries for models (`SeqRec/models/generative/registry.py`) and tasks (`SeqRec/tasks/registry.py`) let you add a new backbone, tokenizer, dataset, or analysis task with minimal boilerplate. |
| **Built-in Diagnostics & Rigor** | Full-catalog evaluation exporting per-user metric vectors (ready for paired significance tests), plus built-in behavior-dropout (`analyze_behavior_dropout`) and sparse-behavior (`analyze_sparse_behavior`) diagnostic tasks. |

### Supported Model Zoo

| Paradigm | Models & Backbones | Entry Script / Branch |
| :--- | :--- | :--- |
| **GAMER Family** *(Decoder-Only TH)* | `Qwen3TemporalHierarchicalFixedSoft` *(AAAI'27 default)*, `Qwen3TemporalHierarchicalFixedBias`, `Qwen3TemporalHierarchicalFactorized*`, `Qwen3TemporalHierarchicalMultiView*` | `scripts/train_SMB_decoder.sh` |
| **Generative Decoder-Only** | `Qwen3`, `Qwen3Moe`, `Qwen3Session`, `Qwen3SessionMoe`, `Qwen3Multi` *(+ Causal/Dense/Geq/Reverse/RouterMoe/Soft variants)*, `Qwen3SessionMulti`, `Llama` / `LlamaMulti` | `scripts/train_decoder.sh` / `train_MB_decoder.sh` / `train_SMB_decoder.sh` |
| **Generative Encoder-Decoder** | `TIGER` (T5-based), `PBATransformer` (MBGen-style behavior-aware Transformer) | `scripts/train_decoder.sh` / `train_MB_decoder.sh` / `train_SMB_decoder.sh` |
| **Discriminative Sequential & MB** | `GRU4Rec`, `SASRec`, `BERT4Rec`, `PBAT`, `MBHT`, `MBSTR`, `END4Rec` *(+ behavior-aware variants)* | `scripts/train_SMB_rec.sh` |
| **User Response Prediction (CVR / CTR)** | `MeanPooling`, `DIN`, `DIEN`, `DSIN`, `BST`, `HSTU`, `SASRecCVR`, and **GAMER** (`Cold Start` / `Frozen Probe` / `Full Fine-tune`) | [`ranking`](https://github.com/wzf2000/GAMER/tree/ranking) branch |
| **Item Tokenizers** | `RQ-VAE` (+ CF alignment & Sinkhorn), `RQ-Kmeans` (+ optional CF / dim-reduction), `CID` (Chunked IDs), `RID` (Random IDs), pretrained `SID` | `scripts/train_RQVAE.sh`, `scripts/tokenize.sh` |

---

## 📊 Main Results

### 1. Core-Behavior Item Retrieval

Results under the full-catalog session-held-out protocol (Table 2 in the AAAI 2027 paper). Best baseline is *italicized*; best overall is **bold**.

<table>
<tr>
<td valign="top">

**ShortVideoAD (Conversion)**

| Model | HR@5 | HR@10 | R@10 | N@5 | N@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GRU4Rec | 0.0870 | 0.1393 | 0.1016 | 0.0442 | 0.0574 |
| SASRec | 0.0894 | 0.1455 | 0.1051 | 0.0438 | 0.0577 |
| BERT4Rec | 0.0747 | 0.1212 | 0.0849 | 0.0362 | 0.0474 |
| TIGER | 0.0873 | 0.1342 | 0.0970 | 0.0447 | 0.0559 |
| SASRec<sub>B</sub> | 0.0891 | 0.1471 | 0.1059 | 0.0449 | 0.0592 |
| MBHT | 0.0951 | 0.1526 | 0.1073 | 0.0480 | 0.0619 |
| MB-STR | 0.0940 | 0.1515 | 0.1104 | 0.0488 | 0.0631 |
| TIGER<sub>MB</sub> (SID) | 0.0967 | 0.1505 | 0.1094 | 0.0497 | 0.0627 |
| MBGen (CID) | 0.1009 | 0.1531 | 0.1090 | 0.0510 | 0.0635 |
| MBGen (SID) | *0.1012* | *0.1622* | *0.1205* | *0.0518* | *0.0673* |
| GAMER (CID) | 0.1193 | 0.1803 | 0.1330 | 0.0620 | 0.0771 |
| **GAMER (SID)** | **0.1349** | **0.1981** | **0.1513** | **0.0735** | **0.0900** |
| *Rel. Gain vs. Best* | **+33.30%** | **+22.13%** | **+25.56%** | **+41.89%** | **+33.73%** |

</td>
<td valign="top">

**Public Datasets (CID)**

| Dataset | Model | HR@10 | N@10 |
| :--- | :--- | :---: | :---: |
| **Tmall** *(Alipay)* | SASRec | 0.0768 | 0.0533 |
| | TIGER | *0.5810* | *0.4688* |
| | PBAT | 0.2827 | 0.2189 |
| | MB-STR | 0.3282 | 0.2632 |
| | MBGen (CID) | 0.5721 | 0.4672 |
| | **GAMER (CID)** | **0.5851** | **0.4864** |
| **JData** *(Purchase)* | SASRec | 0.5217 | 0.3860 |
| | TIGER | 0.6478 | *0.4800* |
| | PBAT | 0.5348 | 0.3601 |
| | MB-STR | *0.6522* | 0.4646 |
| | MBGen (CID) | 0.6164 | 0.4520 |
| | **GAMER (CID)** | **0.7261** | **0.5503** |

</td>
</tr>
</table>

### 2. Behavior-Conditioned Generation & User Response Prediction

<table>
<tr>
<td valign="top">

**Behavior-Conditioned Generation (ShortVideoAD, SID)**

| Model | Play N@10 | Click N@10 | Conv. N@10 | Pooled H@10 / N@10 |
| :--- | :---: | :---: | :---: | :---: |
| SASRec<sub>B</sub> | 0.0563 | 0.0465 | 0.0592 | 0.1695 / 0.0550 |
| MB-STR | 0.0507 | 0.0474 | 0.0631 | 0.1595 / 0.0518 |
| TIGER<sub>MB</sub> (SID) | 0.0544 | 0.0457 | 0.0627 | 0.1627 / 0.0540 |
| MBGen (SID) | *0.0601* | *0.0556* | *0.0673* | *0.1774* / *0.0603* |
| **GAMER (SID)** | **0.0741** | **0.0705** | **0.0900** | **0.2121** / **0.0756** |

</td>
<td valign="top">

**User Response Prediction — CVR (ShortVideoAD)**

| Method / Setting | AUC ↑ | PR-AUC ↑ | GAUC ↑ |
| :--- | :---: | :---: | :---: |
| DIN | 0.7266 | 0.2110 | 0.5936 |
| DIEN | 0.7254 | 0.2146 | 0.5902 |
| BST | 0.7331 | 0.2157 | 0.5756 |
| HSTU | 0.6874 | 0.1432 | 0.5629 |
| GAMER Cold Start | 0.7548 | *0.2548* | 0.5043 |
| GAMER Frozen Probe *(257 params)* | *0.7812* | 0.2339 | *0.6183* |
| **GAMER Full Fine-tune** | **0.8129** | **0.2960** | **0.6224** |

</td>
</tr>
</table>

> **Online A/B Test**: Deployed in a production short-video advertising ranking system serving hundreds of millions of users, GAMER delivered **+2.107% conversions** and **+2.189% advertising spend** on target traffic.

---

## 📦 Datasets & ShortVideoAD

### Benchmark Overview

| Dataset | Users | Items | Sessions | Interactions | Behaviors / Levels | Core Behavior | Pretrained SID | Directory |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **ShortVideoAD** *(Full)* | 48,779 | 168,530 | 1,874,719 | 7,877,083 | 3 / 3 | Conversion (`cvr`) | ✅ | [`data/ShortVideoAD`](./data/ShortVideoAD) *(Git LFS)* |
| **ShortVideoAD-demo** | 5,960 | 25,886 | — | 91,854 | 3 / 3 | Conversion (`conversion`) | ✅ | [`data/ShortVideoAD-demo`](./data/ShortVideoAD-demo) *(~5 MB)* |
| **Tmall** (`Tmall-24-0.25-V3`) | 217,374 | 379,450 | 856,756 | 3,818,122 | 4 / 3 | Alipay (`alipay`) | ❌ *(CID)* | [`data/Tmall-24-0.25-V3`](./data/Tmall-24-0.25-V3) |
| **JData** (`JData-V3`) | 10,010 | 17,100 | 195,860 | 1,643,212 | 5 / 4 | Purchase (`buy`) | ❌ *(CID)* | [`data/JData-V3`](./data/JData-V3) |

### Fetching Full Datasets (Git LFS)

Large benchmark files (including the full `ShortVideoAD` dataset) are tracked with **Git LFS**. Pull them after cloning:

```bash
git lfs install
git lfs pull
```

> **Want to try the pipeline without Git LFS?** Use [`data/ShortVideoAD-demo`](./data/ShortVideoAD-demo) (5,960 users, 91,854 interactions, ~5 MB JSON — see [`data/ShortVideoAD-demo/README.md`](./data/ShortVideoAD-demo/README.md)) or [`data/Toy`](./data/Toy), both committed directly in Git.

`SeqRec` also supports additional public benchmarks (`Beauty`, `Instruments`, `Yelp`, `Retail`, `KuaiRec`) and any custom dataset formatted according to [`docs/datasets.md`](./docs/datasets.md).

---

## ⚡ Quick Start

### 1. Environment Setup

We recommend **Python 3.12+** and **PyTorch 2.7+** (tested on Python 3.12.11, PyTorch 2.7.1, CUDA 12.6).

```bash
git clone https://github.com/wzf2000/GAMER.git
cd GAMER

# 1. Install PyTorch matching your CUDA version (example: CUDA 12.6)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 2. Install remaining dependencies
pip install -r requirements.txt
```

### 2. 5-Minute End-to-End Smoke Test (Single GPU, Zero LFS)

Verify the full GAMER training and constrained-decoding evaluation loop on `ShortVideoAD-demo` (with `--debug` disabling WandB logging):

```bash
# Train GAMER (T-Hier Attention + Fixed Soft Prior + 4x sparse-history augmentation)
dataset=ShortVideoAD-demo original=1 batch_size=64 tasks=smb_explicit_decoder_4 \
gpu=0 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/train_SMB_decoder.sh \
    --max_his_len 100 \
    --num_train_epochs 2 \
    --debug

# Evaluate Core-Behavior Retrieval & Behavior-Conditioned Generation (beam size 20)
dataset=ShortVideoAD-demo original=1 batch_size=64 tasks=smb_explicit_decoder_4 \
gpu=0 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/test_SMB_decoder.sh \
    --max_his_len 100
```

---

## 🔬 Reproducing AAAI 2027 Experiments

All shell scripts automatically launch `torchrun` DDP for multi-GPU setups, derive `per_device_batch_size = batch_size / gpu_num`, and forward trailing Hugging Face / argparse arguments directly to `main.py`.

### 1. GAMER on ShortVideoAD (Pretrained SIDs)

Our paper uses an effective batch size of `4096` (`batch_size=2048` across 4 GPUs × `gradient_accumulation_steps=2`), learning rate `5e-4`, cosine schedule with `0.1` warmup, `max_his_len=100`, and `patience=20`:

```bash
# Pretraining (4 GPUs; adjust gpu / batch_size / gradient_accumulation_steps to keep effective batch size 4096)
dataset=ShortVideoAD original=1 batch_size=2048 tasks=smb_explicit_decoder_4 \
gpu=0,1,2,3 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/train_SMB_decoder.sh \
    --max_his_len 100 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-4 \
    --warmup_ratio 0.1 \
    --patience 20

# Full-catalog evaluation (Core-Behavior Item Retrieval & Behavior-Conditioned Item Generation)
dataset=ShortVideoAD original=1 batch_size=256 tasks=smb_explicit_decoder_4 \
gpu=0,1,2,3 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/test_SMB_decoder.sh \
    --max_his_len 100
```

### 2. GAMER on Tmall & JData (Chunked Item IDs, V3 Hierarchy Schema)

Public e-commerce benchmarks use V3 behavior-hierarchy separation (`click ≺ {collect, cart} ≺ alipay` for Tmall; `view ≺ click ≺ {collect, cart} ≺ buy` for JData) with shuffled Chunked Item IDs (`chunk_size=64`):

```bash
# Step 1: Generate shuffled Chunked Item IDs (no external text embeddings needed)
dataset=Tmall-24-0.25-V3 cid=1 shuffle=1 chunk_size=64 bash ./scripts/tokenize.sh
dataset=JData-V3         cid=1 shuffle=1 chunk_size=64 bash ./scripts/tokenize.sh

# Step 2: Train GAMER (replace dataset with JData-V3 for JData)
dataset=Tmall-24-0.25-V3 cid=1 shuffle=1 chunk_size=64 \
batch_size=2048 tasks=smb_explicit_decoder_4 \
gpu=0,1,2,3 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/train_SMB_decoder.sh \
    --max_his_len 100 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-4 \
    --warmup_ratio 0.1 \
    --patience 20

# Step 3: Evaluate
dataset=Tmall-24-0.25-V3 cid=1 shuffle=1 chunk_size=64 \
batch_size=256 tasks=smb_explicit_decoder_4 \
gpu=0,1,2,3 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/test_SMB_decoder.sh \
    --max_his_len 100
```

### 3. User Response Prediction (CVR & CTR)

The downstream CVR and CTR adaptation pipeline (GAMER `Cold Start` / `Frozen Probe` / `Full Fine-tune` + `MeanPooling`, `DIN`, `DIEN`, `DSIN`, `BST`, `HSTU` baselines) lives on the dedicated [`ranking`](https://github.com/wzf2000/GAMER/tree/ranking) branch:

```bash
git checkout ranking

# Run GAMER CVR adaptation (frozen_probe, cold_start, full_finetune) from a pretrained checkpoint
task=cvr dataset=ShortVideoAD gpu=0,1,2,3 \
backbone=Qwen3TemporalHierarchicalFixedSoft \
pretrained_model=./checkpoint/SMB-decoder/ShortVideoAD/smb_explicit_decoder_4/Qwen3TemporalHierarchicalFixedSoft/original \
bash ./scripts/train_test_SMB_ranking_decoder.sh

# Switch to task=ctr for Click-Through Rate prediction
```

<details>
<summary><b>More Reproduction Commands: Baselines, Ablations & Diagnostic Analysis</b></summary>

```bash
# Standard Qwen3 decoder / TIGER / PBATransformer (MBGen) generative baselines
dataset=ShortVideoAD original=1 batch_size=2048 tasks=smb_explicit_decoder_4 \
gpu=0,1,2,3 backbone=Qwen3 \
bash ./scripts/train_SMB_decoder.sh --max_his_len 100 --gradient_accumulation_steps 2

dataset=ShortVideoAD original=1 batch_size=2048 tasks=smb_explicit \
gpu=0,1,2,3 backbone=PBATransformer \
bash ./scripts/train_SMB_decoder.sh --max_his_len 50 --gradient_accumulation_steps 2

# Discriminative sequential & multi-behavior baselines (GRU4Rec, SASRec, BERT4Rec, PBAT, MBHT, MBSTR, END4Rec)
dataset=ShortVideoAD batch_size=4096 tasks=smb_dis test_task=smb_dis \
gpu=0 backbone=MBSTR \
bash ./scripts/train_SMB_rec.sh --max_his_len 100

# GAMER ablations: without soft prior (Qwen3TemporalHierarchicalFixedBias) or augmentation factor 0/2/8
dataset=ShortVideoAD original=1 batch_size=2048 tasks=smb_explicit_decoder_4 \
gpu=0,1,2,3 backbone=Qwen3TemporalHierarchicalFixedBias \
bash ./scripts/train_SMB_decoder.sh --max_his_len 100 --gradient_accumulation_steps 2

# Diagnostic analysis: behavior-dropout sensitivity & sparse target behavior evaluation
dataset=ShortVideoAD original=1 tasks=smb_explicit_decoder_4 \
gpu=0 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/analyze_behavior_dropout.sh --max_his_len 100

dataset=ShortVideoAD original=1 tasks=smb_explicit_decoder_4 \
gpu=0 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/analyze_sparse_behavior.sh --max_his_len 100
```

</details>

---

## 🛠️ General-Purpose Usage & Extending `SeqRec`

`SeqRec` is designed so you can adopt it as a standalone research workbench for **any** sequential or generative recommendation project.

### Unified CLI Discovery

Every pipeline is registered under `main.py`. Inspect any task's full set of options with `--help`:

```bash
python main.py --help
python main.py train_SMB_decoder --help
python main.py tokenize --help
```

### End-to-End Custom Dataset & Semantic ID Pipeline

Bring your own dataset (single-behavior, multi-behavior, or session-wise multi-behavior) by following the lightweight JSON schema in [`docs/datasets.md`](./docs/datasets.md), then run the tokenization-to-generation pipeline:

```bash
# Option A: Semantic IDs via LLM embeddings + RQ-VAE (or RQ-Kmeans with rq_kmeans=1)
dataset=MyDataset gpu=0 semantic_model=llama-3.1 bash ./scripts/generate_sem_emb.sh
dataset=MyDataset gpu=0,1,2,3 bash ./scripts/train_RQVAE.sh
dataset=MyDataset gpu=0 bash ./scripts/tokenize.sh

# Option B: Zero-side-information Chunked Item IDs (CID) or Random IDs (RID)
dataset=MyDataset cid=1 shuffle=1 chunk_size=64 bash ./scripts/tokenize.sh

# Train & evaluate on Single-Behavior, Multi-Behavior, or Session-Wise Multi-Behavior
dataset=MyDataset backbone=TIGER   gpu=0,1 bash ./scripts/train_decoder.sh
dataset=MyDataset backbone=Qwen3   gpu=0,1 bash ./scripts/train_MB_decoder.sh
dataset=MyDataset backbone=Qwen3TemporalHierarchicalFixedSoft gpu=0,1 bash ./scripts/train_SMB_decoder.sh
```

### Pluggable Sequence Augmentation Policies

Beyond fixed random-ratio dropping (`smb_explicit_decoder_<k>`), `SeqRec` provides a declarative policy engine (`tasks=smb_policy_decoder`) in [`SeqRec/datasets/session_behavior/augmentation_policies.py`](./SeqRec/datasets/session_behavior/augmentation_policies.py) supporting `time_decay`, session-level, dataset-proportion, user-adaptive, target-conditioned, and hybrid multi-view policies:

```bash
dataset=ShortVideoAD original=1 batch_size=2048 tasks=smb_policy_decoder \
gpu=0,1,2,3 backbone=Qwen3TemporalHierarchicalFixedSoft \
bash ./scripts/train_SMB_decoder.sh \
    --max_his_len 100 \
    --sequence_augmentation time_decay \
    --augmentation_views 4 \
    --time_decay_tau 48.0
```

### Extending the Codebase in 3 Steps

- **Add a New Generative Backbone**: Implement your Hugging Face-compatible model under `SeqRec/models/generative/`, add a config folder under `config/s2s-models/<YourModel>/`, and register one `GenerativeBackboneSpec` entry in [`SeqRec/models/generative/registry.py`](./SeqRec/models/generative/registry.py). All training, DDP, and constrained-decoding scripts will resolve it automatically.
- **Add a New Task / Analysis Pipeline**: Subclass `Task` (or `BaseGenerativeTrainTask` / `_BaseDecoderTestTask`) under `SeqRec/tasks/` and add one lazy-import line to `TASK_SPECS` in [`SeqRec/tasks/registry.py`](./SeqRec/tasks/registry.py).
- **Add a Custom Augmentation Policy**: Implement `SequenceAugmentationPolicy` in [`SeqRec/datasets/session_behavior/augmentation_policies.py`](./SeqRec/datasets/session_behavior/augmentation_policies.py).

For complete script flags and dataset schemas, see [`docs/scripts.md`](./docs/scripts.md) and [`docs/datasets.md`](./docs/datasets.md).

---

## 📁 Repository Structure

```text
GAMER/
├── main.py                              # Unified CLI entrypoint for all 14+ registered pipelines
├── requirements.txt                     # Python dependencies (PyTorch 2.7+, Transformers 4.51, DeepSpeed, WandB)
├── assets/                              # Paper figures for README & documentation
├── config/
│   ├── s2s-models/                      # Hugging Face configs for GAMER (Qwen3TemporalHierarchical*), Qwen3, TIGER, PBATransformer, Llama
│   └── dis-models/                      # Configs for discriminative baselines (SASRec, BERT4Rec, GRU4Rec, MBHT, MBSTR, PBAT, END4Rec)
├── data/
│   ├── ShortVideoAD/                    # Full ShortVideoAD benchmark (Git LFS)
│   ├── ShortVideoAD-demo/               # Lightweight 5% chronological demo subset (no LFS required)
│   ├── Tmall-24-0.25-V3/ & JData-V3/    # V3 hierarchy-separated public multi-behavior datasets
│   └── Toy/                             # Minimal format reference dataset
├── docs/
│   ├── datasets.md                      # Single-, multi-, and session-wise multi-behavior data format specs
│   └── scripts.md                       # Shell wrapper & CLI passthrough guide
├── scripts/                             # Multi-GPU DDP training, evaluation, tokenization & analysis launchers
│   └── lib/                             # Shared bash helpers (backbone routing, tokenization, paths, runtime)
├── SeqRec/                              # Core modular recommendation library
│   ├── datasets/                        # Datasets, loaders, collators & pluggable sequence augmentation engine
│   ├── evaluation/                      # Full-catalog ranking metrics & per-user metric accumulators
│   ├── generation/                      # Trie-based constrained beam decoding
│   ├── models/
│   │   ├── generative/                  # GAMER (qwen3/temporal_hierarchical.py), Qwen3*, Llama*, TIGER, PBATransformer + registry
│   │   ├── discriminative/              # GRU4Rec, SASRec, BERT4Rec, PBAT, MBHT, MBSTR, END4Rec
│   │   └── tokenizer/                   # RQ-VAE tokenizer & Sinkhorn quantization
│   ├── modules/                         # Reusable layers (Transformer, HGNN, MBSTR, PBAT) & losses
│   ├── tasks/                           # Lazy-registered pipelines: tokenization/, training/, evaluation/, analysis/
│   ├── trainers/                        # RQ-VAE & discriminative trainers
│   └── utils/                           # Typed argparse/config helpers, logging, runtime & k-means utilities
└── tests/                               # Unit & regression tests for datasets and TH models
```

---

## 📝 Citation

If you find **GAMER**, the **ShortVideoAD** dataset, or the **`SeqRec`** framework helpful in your research, please consider starring ⭐ this repository and citing our paper:

```bibtex
@inproceedings{wang2027gamer,
  title     = {Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation},
  author    = {Wang, Zhefan and Gu, Siyu and Yan, Guokai and Yu, Jinbei and Chen, Jingyan and Guo, Yunhe and Jiang, Peng and Zhang, Min},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  eprint    = {2511.03155},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url       = {https://arxiv.org/abs/2511.03155}
}
```

---

## 📄 License & Acknowledgements

- **Code**: Released under the **MIT License**.
- **ShortVideoAD Dataset**: Released for non-commercial academic research use under **CC BY-NC 4.0**. The dataset contains only anonymized identifiers, behavior labels, exposure timestamps, session boundaries, and pretrained semantic item codes (no raw media, demographics, or PII).
- **Funding**: This work is supported by the Natural Science Foundation of China (Grant No. U26B2083).
- **Acknowledgements**: Our framework builds upon the open-source ecosystem including [Hugging Face Transformers](https://github.com/huggingface/transformers), [TIGER](https://arxiv.org/abs/2305.05065), [MBGen](https://arxiv.org/abs/2409.02472), [RecBole](https://github.com/RUCAIBox/RecBole), and [SSLRec](https://github.com/HKUDS/SSLRec).
