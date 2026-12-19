# CSSAM

English | [简体中文](README_zh-CN.md)

![CSSAM cover](assets/CSSAM_github_cover.jpg)

# Cross-Scale Sparse Attention for Referring Segmentation in Remote Sensing

Yuxi Li, Lu Si, Xia Liao, Yidong Shen, Zheng Wei, Jun Zhang, Xin Yuan

[Paper on arXiv](https://arxiv.org/abs/2610.33551)

CSSAM is a referring segmentation model for remote sensing imagery. Given an image and a text description, it predicts a mask for the described region. Cross-scale multimodal fusion (CMFM) exchanges information between image and text features, while text-guided sparse attention (DMSHA) gathers relevant features across scales.

## Model overview

![Figure 4. Overall CSSAM architecture](assets/figures/figure-4.png)

*Figure 4. Visual and textual encoders, cross-scale multimodal fusion, sparse attention, a fusion gate, and the segmentation head.*

<details>
<summary>Motivation and sparse attention details</summary>

![Figure 1. Motivation and design comparison](assets/figures/figure-1.png)

*Figure 1. Cross-scale dependencies and sparse targets motivate cross-scale fusion and sparse attention.*

![Figure 5. DMSHA architecture](assets/figures/figure-5.png)

*Figure 5. Text-conditioned offset prediction, cross-scale key-value sampling, and sparse cross-modal attention.*

</details>

## M³RRSIS-D

We introduce M³RRSIS-D, a benchmark with 5,603 images and 66,305 image-expression-mask records. Its three annotated dimensions cover multiple target instances (M¹), multi-hop expressions (M²), and descriptions of the same target at different levels of detail (M³).

![Figure 2. M³RRSIS-D overview](assets/figures/figure-2.png)

*Figure 2. Examples of the three dimensions, target-size distributions, frequent words, and object categories.*

<details>
<summary>Data sources and annotation workflow</summary>

![Figure 3. Data sources and annotation workflow](assets/figures/figure-3.png)

*Figure 3. Images from detection and segmentation datasets are annotated and independently checked by two annotator groups.*

</details>

## Code and dataset release

This repository provides **TXT and JSON** annotations for training and validation. **We recommend using the TXT format.**

## 1. Directory Structure

```text
TXT_version/
  annotations/             TXT annotations (10 files)
  train.ps1 / train.sh      TXT training entry points
  eval.ps1 / eval.sh        TXT validation entry points
JSON_version/
  annotations/
    instances.json         Shared image and mask index
    refs(unc).json          Main training and validation splits, selected by split
    refs(M1_val).json       M¹ validation subset
    refs(M2_val).json       M² validation subset
    refs(M3_val).json       M³ validation subset
    refs(M3_L1_val).json    L1 validation subset (L2–L5 are also provided)
  train.ps1 / train.sh      JSON training entry points
  eval.ps1 / eval.sh        JSON validation entry points
data/images/               Images
data/masked/               Target masks
checkpoints/               Shared CSSAM weights and local BERT files
project/refseg_runtime/    Model and runtime code
project/delivery/scripts/  Single-GPU training and validation scripts
tools/build_json_from_txt.py  TXT-to-JSON conversion tool
```

TXT and JSON annotations share the same images, masks, and checkpoints. M1/M2/M3 in filenames correspond to M¹/M²/M³ in the paper.

## 2. Dataset Size and Lists

Each record pairs an image with an English expression and a target mask. The training split contains 4,842 images and 57,720 records; the validation split contains 761 images and 8,585 records. The M¹/M²/M³ and L¹–L⁵ lists are validation subsets for evaluating individual dimensions and levels.

| TXT file | JSON references file | Split | Records |
|---|---|---|---:|
| merged_train_trimmed.txt | refs(unc).json | train | 57,720 |
| merged_val_trimmed.txt | refs(unc).json | val | 8,585 |
| M1_val_trimmed.txt | refs(M1_val).json | val | 998 |
| M2_val_trimmed.txt | refs(M2_val).json | val | 2,974 |
| M3_val_trimmed.txt | refs(M3_val).json | val | 7,071 |
| M3_L1_val_trimmed.txt | refs(M3_L1_val).json | val | 2,509 |
| M3_L2_val_trimmed.txt | refs(M3_L2_val).json | val | 2,509 |
| M3_L3_val_trimmed.txt | refs(M3_L3_val).json | val | 1,448 |
| M3_L4_val_trimmed.txt | refs(M3_L4_val).json | val | 484 |
| M3_L5_val_trimmed.txt | refs(M3_L5_val).json | val | 121 |

Counts in the table are list rows, including repeated records. The training and validation lists contain 57,649 and 8,577 unique image-expression-mask triples, respectively. The M¹/M²/M³ subsets can overlap; evaluate each subset using its own list.

## 3. TXT Format

Each line is a UTF-8 record with five tab-separated fields enclosed in braces:

```text
{dataset}<TAB>{splitBy}<TAB>{image_path}<TAB>{expression}<TAB>{mask_path}
```

`<TAB>` represents a tab character.

| Column | Meaning |
|---|---|
| dataset | Dataset name: `M³RRSIS-D` |
| splitBy | Split convention: `unc`; the selected annotation file determines train/val membership |
| image_path | Image path relative to `data/images/` |
| expression | Complete English referring expression |
| mask_path | Target mask path relative to `data/masked/` |

Use `merged_train_trimmed.txt` for training and `merged_val_trimmed.txt` for validation. Image paths retain directory names from their source datasets; split membership follows the annotation list.

Images are read as RGB and masks as grayscale. With `gt_positive`, **0 is background and positive values are foreground**. One mask can contain multiple target objects. Predictions are binarized at a threshold of 0.3.

## 4. JSON Format

JSON annotations use a **RefCOCO-style structure with external mask files**. Select this format with `--ann-format refcoco`; the JSON entry points set this option automatically.

`instances.json` contains:

```json
{
  "images": [
    {"id": 1, "file_name": "2021LoveDA/train/Rural/0.png", "width": 1024, "height": 1024}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "mask_path": "2021LoveDA/train/Rural/0-1.png"}
  ],
  "categories": [{"id": 1, "name": "referred_region"}]
}
```

`images` stores image IDs, paths, and dimensions. Each entry in `annotations` links an image to its target mask through `image_id` and `mask_path`. The shared category `referred_region` has `category_id=1`. Mask files are stored under `data/masked/`.

Each `refs(...).json` file stores the referring expressions. A ref contains one sentence and links to an image and mask:

```json
[
  {
    "ref_id": 1,
    "image_id": 1,
    "ann_id": 1,
    "category_id": 1,
    "split": "train",
    "dataset": "M³RRSIS-D",
    "split_by": "unc",
    "sent_ids": [1],
    "sentences": [{"sent_id": 1, "raw": "Red roofed building on the right side of the road"}],
    "source_txt": "merged_train_trimmed.txt",
    "source_line": 1,
    "source_raw_line": "TXT line with braces and tab separators",
    "source_line_ending": "\r\n"
  }
]
```

`ref_id` and `sent_id` identify the ref and sentence. `ann_id` links to `instances.annotations.id`, `split` selects `train` or `val`, and `sentences.raw` contains the English expression. The `source_*` fields record the TXT filename, 1-based line number, line contents, and line ending. Selecting a split preserves the order of its TXT list.

The text loader trims surrounding whitespace and adds a final period when needed for both formats.

## 5. M Dimensions and L Levels

- **M¹ — Multi-target:** one expression refers to several objects, such as "two adjacent ponds".
- **M² — Multi-hop:** the target is located relative to a reference object, such as "the bus to the right of the parking lot".
- **M³ — Multi-granularity:** the same target is described at different levels of detail, such as "red car" and "red car between two black cars".

M³ expressions are organized into five levels. Filenames use L1–L5 for L¹–L⁵:

| Level | Description |
|---|---|
| L¹ | One salient attribute, such as color |
| L² | Two attributes, such as color and position |
| L³ | More specific object-type or shape details |
| L⁴ | A relation to a reference object |
| L⁵ | Spatial relations involving multiple objects |

Each expression identifies its target independently. Use the supplied subset files for evaluation by dimension or level.

## 6. Installation and Usage

### Download Data and Checkpoints

The repository includes the code and annotation lists.

| Archive | Contents | Baidu Netdisk | Google&nbsp;Drive |
|---|---|---|---|
| `data.zip` | Images and target masks | [Download](https://pan.baidu.com/s/11Y3rU2uHvdPzAD6C6g1cgg?pwd=xmac)&nbsp;(code&nbsp;`xmac`) | [Download](https://drive.google.com/file/d/1noYRghWCSU0KbzFPXhDFVULsk3llLQyD/view?usp=drivesdk) |
| `checkpoints.zip` | CSSAM initial weights, epoch 40 inference weights and local BERT files | [Download](https://pan.baidu.com/s/10_jxEWN8v9UpEMQPBTrLLw?pwd=sb7c)&nbsp;(code&nbsp;`sb7c`) | [Download](https://drive.google.com/file/d/1Fb5pYibxd-PGBKZODEYwNOCBgv_YU-Ca/view?usp=drivesdk) |

Extract both archives into the repository root so that the resulting structure is:

```text
<repository root>/
  README.md
  requirements.txt
  TXT_version/
    annotations/
  JSON_version/
    annotations/
  project/
  tools/
  data/
    images/
    masked/
  checkpoints/
    M3RRSISD/
      M3RRSISD.initial.state_dict.pth
      M3RRSISD.state_dict.pth
    bert-base-uncased/
      config.json
      model.safetensors
      tokenizer.json
      tokenizer_config.json
      vocab.txt
      ...
```

After extraction, images should be under `data/images/`, masks under `data/masked/`, and weights under `checkpoints/`. Both annotation formats use these shared folders.

### Environment and Commands

The tested environment uses Python 3.9, PyTorch 2.1.0, torchvision 0.16.0, and CUDA 12.1. Install the dependencies at the repository root:

```bash
conda create -n CSSAM python=3.9 -y
conda activate CSSAM
pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 12.1 build of PyTorch. Training and validation load BERT and CSSAM weights from `checkpoints/`.

We recommend training for **40 epochs**, the default for both TXT and JSON entry points. Use `-MaxEpochs` in PowerShell or `REFSEG_MAX_EPOCHS` on Linux to change the training duration.

PowerShell:

```powershell
conda activate CSSAM
# Main validation split: MaxSamples 0 means all records; use 1 for a single sample
.\TXT_version\eval.ps1 -Subset val -MaxSamples 0
.\JSON_version\eval.ps1 -Subset val -MaxSamples 0
# Subset validation (options: val, M1, M2, M3, L1, L2, L3, L4, L5)
.\TXT_version\eval.ps1 -Subset L3 -MaxSamples 0
# Continue training from existing CSSAM model weights
.\TXT_version\train.ps1
# Start training from the provided initial weights
.\TXT_version\train.ps1 -FromScratch
```

For JSON training, replace `TXT_version` with `JSON_version`. Use `-PythonBin` to select a Python executable and `-WorkDir` to set the training output directory.

Linux:

```bash
bash TXT_version/eval.sh --subset val --max-samples 0
bash JSON_version/eval.sh --subset M1 --max-samples 0
bash TXT_version/train.sh
bash TXT_version/train.sh --from-scratch
```

Linux entry points accept `PYTHON_BIN` and `REFSEG_*` environment variables; run them with `--help` for options. PowerShell options are listed in each PS1 file's parameter block.

Validation results are saved under `outputs/`. Use `-OutputRoot` in PowerShell to choose another location.

### Training and resuming from a checkpoint

Use `refseg_runtime.train_ddp` for both single-GPU and multi-GPU training. It reads the TXT annotations and starts new runs from `M3RRSISD.initial.state_dict.pth`. By default, training uses a batch size of 1 per GPU, a learning rate of `1e-5` and a random seed of `42`.

Run `cd project` once from the repository root. Choose the start or resume command below for your GPU count. `--epochs 40` sets the total number of epochs, including any already completed.

`--resume` restores the model, optimizer and training progress from `latest.training.pth` in the work directory. The TXT and JSON launch scripts above load model weights only.

#### Multi-GPU training

This example uses eight GPUs on one machine. For a new run, set `--nproc-per-node` to the number of GPUs you want to use, with one process per GPU. We recommend resuming with the same GPU count.

Start from the initial weights

```bash
torchrun --standalone --nproc-per-node=8 -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/ddp --epochs 40
```

Resume from the latest full checkpoint

```bash
torchrun --standalone --nproc-per-node=8 -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/ddp --epochs 40 --resume ../outputs/ddp/latest.training.pth
```

#### Single-GPU training

Start from the initial weights

```bash
python -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/single --epochs 40
```

Resume from the latest full checkpoint

```bash
python -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/single --epochs 40 --resume ../outputs/single/latest.training.pth
```

See `LICENSE` for the code license; the source datasets and BERT model are subject to their respective licenses.

## 7. Experimental results

All values are percentages. mIoU is the mean per-query IoU, oIoU is the summed intersection divided by the summed union, and P@τ is the percentage of queries with IoU ≥ τ. **Bold** marks the best result; <ins>underlining</ins> marks the second best. A dash indicates an unreported metric.

### M³RRSIS-D — validation

Compared with the paper version, we refined the initialization using Grounding DINO weights. The CSSAM row reports the final checkpoint after 40 epochs, evaluated on the 8,585 validation samples in this release at 800×800. Results for other methods are unchanged from the paper.

| Method | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 | oIoU | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CMPC](https://openaccess.thecvf.com/content_CVPR_2020/html/Huang_Referring_Image_Segmentation_via_Cross-Modal_Progressive_Comprehension_CVPR_2020_paper.html) · [Code](https://github.com/spyflying/CMPC-Refseg) | 64.07 | 57.61 | 49.32 | 37.23 | 19.61 | 71.70 | 57.50 |
| [CMPC+](https://doi.org/10.1109/TPAMI.2021.3079993) · [Code](https://github.com/spyflying/CMPC-Refseg) | 64.03 | 57.71 | 49.64 | 37.43 | 20.14 | 71.32 | 57.08 |
| [LAVT](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html) · [Code](https://github.com/yz93/LAVT-RIS) | 73.35 | 67.83 | 61.02 | 49.99 | 30.03 | 80.42 | 65.93 |
| [RMSIN](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html) · [Code](https://github.com/Lsan2401/RMSIN) | 63.75 | 58.00 | 51.02 | 41.98 | 27.60 | 76.50 | 58.03 |
| [FIANet](https://doi.org/10.1109/TGRS.2024.3522293) · [Code](https://github.com/Shaosifan/FIANet) | <ins>79.65</ins> | <ins>74.16</ins> | <ins>67.45</ins> | <ins>56.11</ins> | 33.55 | 80.77 | <ins>72.63</ins> |
| [RSRefSeg-l](https://doi.org/10.1109/IGARSS55030.2025.11243338) · [Code](https://github.com/KyanChen/RSRefSeg) | 74.86 | 70.46 | 64.45 | 55.32 | <ins>36.90</ins> | <ins>80.85</ins> | 67.99 |
| **CSSAM** | **85.04** | **81.35** | **77.10** | **68.62** | **45.96** | **82.86** | **77.47** |

### RRSIS-D — test

Baseline results on RRSIS-D and RefSegRS are reported by the respective papers.

| Method | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 | oIoU | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CMPC](https://openaccess.thecvf.com/content_CVPR_2020/html/Huang_Referring_Image_Segmentation_via_Cross-Modal_Progressive_Comprehension_CVPR_2020_paper.html) · [Code](https://github.com/spyflying/CMPC-Refseg) | 55.83 | 47.40 | 36.94 | 25.45 | 9.19 | 69.22 | 49.24 |
| [CMPC+](https://doi.org/10.1109/TPAMI.2021.3079993) · [Code](https://github.com/spyflying/CMPC-Refseg) | 57.65 | 47.51 | 36.97 | 24.33 | 7.78 | 68.64 | 50.24 |
| [LAVT](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html) · [Code](https://github.com/yz93/LAVT-RIS) | 66.93 | 60.99 | 51.71 | 39.79 | 23.99 | 76.58 | 59.05 |
| [RMSIN](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html) · [Code](https://github.com/Lsan2401/RMSIN) | 71.96 | 65.76 | 55.16 | 42.03 | 25.02 | 76.50 | 62.27 |
| [FIANet](https://doi.org/10.1109/TGRS.2024.3522293) · [Code](https://github.com/Shaosifan/FIANet) | 74.46 | 66.96 | 56.31 | 42.83 | 24.13 | 76.91 | 64.01 |
| [RSRefSeg-l](https://doi.org/10.1109/IGARSS55030.2025.11243338) · [Code](https://github.com/KyanChen/RSRefSeg) | 74.49 | 68.33 | <ins>58.73</ins> | <ins>48.50</ins> | <ins>30.80</ins> | 77.24 | 64.67 |
| [HTVG](https://doi.org/10.1016/j.patcog.2026.113579) | 75.21 | <ins>69.03</ins> | 57.45 | 43.92 | 24.96 | 77.85 | 64.82 |
| [SBANet](https://doi.org/10.1016/j.isprsjprs.2025.05.014) | <ins>75.91</ins> | — | 57.05 | — | 25.38 | **79.22** | <ins>65.52</ins> |
| [DiffRIS](https://doi.org/10.1016/j.fmre.2025.11.017) | 71.79 | — | 54.64 | — | 26.46 | 76.05 | 62.19 |
| **CSSAM** | **79.26** | **75.18** | **68.97** | **57.25** | **33.78** | <ins>77.90</ins> | **70.97** |

### RefSegRS — test

| Method | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 | oIoU | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| [LAVT](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html) · [Code](https://github.com/yz93/LAVT-RIS) | 70.23 | 55.53 | 30.05 | 14.42 | 4.07 | 76.21 | 57.30 |
| [RMSIN](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html) · [Code](https://github.com/Lsan2401/RMSIN) | 71.60 | 55.97 | 31.87 | 11.72 | 1.93 | 71.73 | 57.78 |
| [FIANet](https://doi.org/10.1109/TGRS.2024.3522293) · [Code](https://github.com/Shaosifan/FIANet) | **84.09** | <ins>77.05</ins> | 61.86 | <ins>33.41</ins> | 7.10 | 78.32 | 68.67 |
| [HTVG](https://doi.org/10.1016/j.patcog.2026.113579) | <ins>83.60</ins> | 76.06 | <ins>63.02</ins> | 32.58 | 7.26 | **80.12** | <ins>68.81</ins> |
| [SBANet](https://doi.org/10.1016/j.isprsjprs.2025.05.014) | 77.02 | — | 44.15 | — | <ins>8.97</ins> | <ins>79.86</ins> | 62.73 |
| [DiffRIS](https://doi.org/10.1016/j.fmre.2025.11.017) | 74.57 | 64.56 | 46.51 | 24.49 | 5.78 | 76.18 | 62.38 |
| **CSSAM** | 83.49 | **78.21** | **67.80** | **51.51** | **24.99** | 79.17 | **73.24** |
