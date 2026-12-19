# CSSAM

简体中文 | [English](README.md)

![CSSAM 封面](assets/CSSAM_github_cover.jpg)

# Cross-Scale Sparse Attention for Referring Segmentation in Remote Sensing

Yuxi Li, Lu Si, Xia Liao, Yidong Shen, Zheng Wei, Jun Zhang, Xin Yuan

[论文原文（arXiv）](https://arxiv.org/abs/2610.33551)

CSSAM 用于遥感图像指代分割：输入一张图像和一句描述，输出对应目标的像素级掩膜。模型通过跨尺度模态对齐融合（CMFM）交换图像与文本信息，再利用文本引导的稀疏注意力（DMSHA）聚合跨尺度特征。

## 模型概览

![图4：CSSAM 整体网络结构](assets/figures/figure-4.png)

*图4：视觉与文本编码器、跨尺度多模态融合、稀疏注意力、融合门和分割头。*

<details>
<summary>研究动机与稀疏注意力细节</summary>

![图1：研究动机与设计对比](assets/figures/figure-1.png)

*图1：跨尺度依赖和稀疏目标分布，引出跨尺度融合与稀疏注意力的设计。*

![图5：DMSHA 模块结构](assets/figures/figure-5.png)

*图5：文本条件下的偏移预测、跨尺度键值采样，以及稀疏跨模态注意力。*

</details>

## M³RRSIS-D 数据集

我们构建了 M³RRSIS-D 基准，包含5,603张图像和66,305条图像—表达—掩膜记录。三个标注维度分别覆盖多个目标实例（M¹）、多跳表达（M²），以及同一目标不同细节程度的描述（M³）。

![图2：M³RRSIS-D 数据集概览](assets/figures/figure-2.png)

*图2：三个维度的示例、目标面积分布、常用词及目标类别。*

<details>
<summary>数据来源与标注流程</summary>

![图3：数据来源与标注流程](assets/figures/figure-3.png)

*图3：从目标检测和语义分割数据集中收集图像，由两组标注人员进行标注与独立核验。*

</details>

## 代码与数据发布

本项目提供 **TXT 和 JSON** 两种标注格式，均可用于训练和验证。**推荐优先使用 TXT 格式。**

## 1. 目录

```text
TXT_version/
  annotations/             TXT标注（10份）
  train.ps1 / train.sh      TXT训练入口
  eval.ps1 / eval.sh        TXT验证入口
JSON_version/
  annotations/
    instances.json         共享的图像和掩膜索引
    refs(unc).json          主训练集和主验证集，通过split选择
    refs(M1_val).json       M¹验证子集
    refs(M2_val).json       M²验证子集
    refs(M3_val).json       M³验证子集
    refs(M3_L1_val).json    L1验证子集（另有L2–L5）
  train.ps1 / train.sh      JSON训练入口
  eval.ps1 / eval.sh        JSON验证入口
data/images/               图像
data/masked/               目标掩膜
checkpoints/               共用CSSAM权重和本地BERT文件
project/refseg_runtime/    模型与运行代码
project/delivery/scripts/  单卡训练和验证脚本
tools/build_json_from_txt.py  TXT转JSON工具
```

TXT和JSON共用图像、掩膜与模型权重。文件名中的M1/M2/M3分别对应论文中的M¹/M²/M³。

## 2. 数据规模与清单

每条记录包含一张图像、一句英文表达和对应的目标掩膜。训练集含4,842张图像、57,720条记录，验证集含761张图像、8,585条记录。M¹/M²/M³和L¹–L⁵清单是验证子集，用于分维度、分层级评估。

| TXT文件 | JSON引用文件 | 划分 | 记录数 |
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

表中数量按清单行数统计，保留重复记录。训练和验证清单分别包含57,649和8,577个不同的图像—表达—掩膜三元组。M¹/M²/M³子集可以重叠，分组评估时使用各自的清单。

## 3. TXT格式

文件采用UTF-8编码，每行包含五个用制表符分隔的字段，每个字段用花括号包裹：

```text
{dataset}<TAB>{splitBy}<TAB>{image_path}<TAB>{expression}<TAB>{mask_path}
```

`<TAB>`表示制表符。

| 列 | 含义 |
|---|---|
| dataset | 数据集名称：`M³RRSIS-D` |
| splitBy | 划分约定：`unc`；训练或验证由所选标注文件决定 |
| image_path | 相对 `data/images/` 的图像路径 |
| expression | 完整英文指代表达 |
| mask_path | 相对 `data/masked/` 的目标掩膜路径 |

训练使用`merged_train_trimmed.txt`，验证使用`merged_val_trimmed.txt`。图像路径保留来源数据集的目录名称，具体划分以标注清单为准。

图像按RGB读取，掩膜按灰度读取。使用`gt_positive`时，**0为背景，正值为前景**。一个掩膜可以包含多个目标，预测掩膜的二值化阈值为0.3。

## 4. JSON格式

JSON标注采用 **RefCOCO风格结构，掩膜单独存放**。加载参数为`--ann-format refcoco`，JSON入口已设置该选项。

`instances.json`包含：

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

`images`记录图像编号、路径和尺寸。`annotations`通过`image_id`和`mask_path`关联图像及其目标掩膜。统一类别为`referred_region`，其`category_id=1`。掩膜文件位于`data/masked/`。

`refs(...).json`保存指代表达。每条ref包含一句描述，并关联对应的图像和掩膜：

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
    "source_raw_line": "包含花括号和制表符的TXT行",
    "source_line_ending": "\r\n"
  }
]
```

`ref_id`和`sent_id`分别标识记录与句子。`ann_id`关联`instances.annotations.id`，`split`选择`train`或`val`，`sentences.raw`存放英文表达。`source_*`字段记录TXT文件名、从1开始的行号、行内容和换行符。选择划分后，记录顺序与对应TXT清单一致。

两种格式加载文本时都会去除首尾空白，并为缺少句末句点的表达补上句点。

## 5. M维度与L层级含义

- **M¹（多目标）**：一句话指向多个待分割目标，例如“两个相邻的池塘”。
- **M²（多跳）**：通过目标与参照物的位置关系进行定位，例如“停车场右侧的公交车”。
- **M³（多粒度表达）**：用不同细节程度描述同一目标，例如“红车”和“两辆黑车之间的红车”。

M³中的表达分为五个层级，文件名中的L1–L5对应L¹–L⁵：

| 层级 | 含义 |
|---|---|
| L¹ | 一个显著属性，如颜色 |
| L² | 两个属性，如颜色和位置 |
| L³ | 更具体的目标类型或形状信息 |
| L⁴ | 目标与参照物之间的关系 |
| L⁵ | 涉及多个目标的空间关系 |

每条表达都能独立指向目标。按维度或层级评估时，使用对应的子集文件。

## 6. 安装与运行

### 下载数据与权重

代码和标注清单已包含在仓库中。

| 压缩包 | 内容 | 百度网盘 | Google&nbsp;Drive |
|---|---|---|---|
| `data.zip` | 图像和目标掩膜 | [下&#8288;载](https://pan.baidu.com/s/11Y3rU2uHvdPzAD6C6g1cgg?pwd=xmac)&#8288;（提&#8288;取&#8288;码&nbsp;`xmac`） | [下载](https://drive.google.com/file/d/1noYRghWCSU0KbzFPXhDFVULsk3llLQyD/view?usp=drivesdk) |
| `checkpoints.zip` | CSSAM 初始权重、第 40 轮推理权重<br>和本地 BERT 文件 | [下&#8288;载](https://pan.baidu.com/s/10_jxEWN8v9UpEMQPBTrLLw?pwd=sb7c)&#8288;（提&#8288;取&#8288;码&nbsp;`sb7c`） | [下载](https://drive.google.com/file/d/1Fb5pYibxd-PGBKZODEYwNOCBgv_YU-Ca/view?usp=drivesdk) |

将两个压缩包解压到仓库根目录，最终目录结构应为：

```text
<仓库根目录>/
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

解压后，图像位于`data/images/`，掩膜位于`data/masked/`，权重位于`checkpoints/`。两种标注格式共用这些目录。

### 环境与命令

已测试环境为Python 3.9、PyTorch 2.1.0、torchvision 0.16.0和CUDA 12.1。在仓库根目录安装依赖：

```bash
conda create -n CSSAM python=3.9 -y
conda activate CSSAM
pip install -r requirements.txt
```

`requirements.txt`安装CUDA 12.1版PyTorch。训练和验证从`checkpoints/`加载BERT及CSSAM权重。

推荐训练 **40 epochs（40轮）**，TXT和JSON入口默认均采用这一设置。可通过PowerShell的`-MaxEpochs`或Linux的`REFSEG_MAX_EPOCHS`调整训练轮数。

PowerShell：

```powershell
conda activate CSSAM
# 主验证集：MaxSamples 0表示全部；改为1仅检查一个样本
.\TXT_version\eval.ps1 -Subset val -MaxSamples 0
.\JSON_version\eval.ps1 -Subset val -MaxSamples 0
# 子集验证（选项：val、M1、M2、M3、L1、L2、L3、L4、L5）
.\TXT_version\eval.ps1 -Subset L3 -MaxSamples 0
# 从现有CSSAM模型权重继续训练
.\TXT_version\train.ps1
# 从发布的初始权重开始训练
.\TXT_version\train.ps1 -FromScratch
```

JSON训练将`TXT_version`换成`JSON_version`即可。`-PythonBin`用于指定Python程序，`-WorkDir`用于设置训练输出目录。

Linux：

```bash
bash TXT_version/eval.sh --subset val --max-samples 0
bash JSON_version/eval.sh --subset M1 --max-samples 0
bash TXT_version/train.sh
bash TXT_version/train.sh --from-scratch
```

Linux入口支持`PYTHON_BIN`和`REFSEG_*`环境变量，具体选项可通过`--help`查看。PowerShell选项见各PS1文件的参数定义。

验证结果保存到`outputs/`。PowerShell可用`-OutputRoot`指定其他位置。

### 训练与断点续训

单卡和多卡均可使用 `refseg_runtime.train_ddp`。该入口读取 TXT 标注，新训练从 `M3RRSISD.initial.state_dict.pth` 开始。默认每张 GPU 每步处理 1 个样本，学习率为 `1e-5`，随机种子为 `42`。

在仓库根目录执行一次 `cd project`，再按 GPU 数量选择下面的启动或续训命令。`--epochs 40` 表示总共训练 40 轮，已完成的轮数计入其中。

`--resume` 使用工作目录中的 `latest.training.pth` 恢复模型、优化器和训练进度。上面的 TXT 和 JSON 启动脚本只加载模型权重。

#### 多卡训练

以下以单机 8 卡为例。启动新训练时，可将 `--nproc-per-node` 设为实际使用的 GPU 数量，每张卡对应一个进程。续训时建议沿用原来的卡数。

从初始权重开始训练

```bash
torchrun --standalone --nproc-per-node=8 -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/ddp --epochs 40
```

从最近的完整断点续训

```bash
torchrun --standalone --nproc-per-node=8 -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/ddp --epochs 40 --resume ../outputs/ddp/latest.training.pth
```

#### 单卡训练

从初始权重开始训练

```bash
python -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/single --epochs 40
```

从最近的完整断点续训

```bash
python -m refseg_runtime.train_ddp --release-root .. --work-dir ../outputs/single --epochs 40 --resume ../outputs/single/latest.training.pth
```

代码许可见`LICENSE`；来源数据集和BERT模型遵循各自的许可。

## 7. 实验结果

以下数值均为百分比。mIoU是各条查询IoU的平均值，oIoU是总交集除以总并集，P@τ是IoU达到阈值τ的查询比例。**加粗**表示最好结果，<ins>下划线</ins>表示次好结果，横线表示论文未报告该指标。

### M³RRSIS-D验证集

相较于论文版本，我们优化了基于 Grounding DINO 的权重初始化。下表的 CSSAM 结果来自第 40 轮末的权重，在本次发布的 8,585 条验证样本上以 800×800 的输入尺寸评估。其他方法保留论文中的结果。

| 方法 | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 | oIoU | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CMPC](https://openaccess.thecvf.com/content_CVPR_2020/html/Huang_Referring_Image_Segmentation_via_Cross-Modal_Progressive_Comprehension_CVPR_2020_paper.html) · [代码](https://github.com/spyflying/CMPC-Refseg) | 64.07 | 57.61 | 49.32 | 37.23 | 19.61 | 71.70 | 57.50 |
| [CMPC+](https://doi.org/10.1109/TPAMI.2021.3079993) · [代码](https://github.com/spyflying/CMPC-Refseg) | 64.03 | 57.71 | 49.64 | 37.43 | 20.14 | 71.32 | 57.08 |
| [LAVT](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html) · [代码](https://github.com/yz93/LAVT-RIS) | 73.35 | 67.83 | 61.02 | 49.99 | 30.03 | 80.42 | 65.93 |
| [RMSIN](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html) · [代码](https://github.com/Lsan2401/RMSIN) | 63.75 | 58.00 | 51.02 | 41.98 | 27.60 | 76.50 | 58.03 |
| [FIANet](https://doi.org/10.1109/TGRS.2024.3522293) · [代码](https://github.com/Shaosifan/FIANet) | <ins>79.65</ins> | <ins>74.16</ins> | <ins>67.45</ins> | <ins>56.11</ins> | 33.55 | 80.77 | <ins>72.63</ins> |
| [RSRefSeg-l](https://doi.org/10.1109/IGARSS55030.2025.11243338) · [代码](https://github.com/KyanChen/RSRefSeg) | 74.86 | 70.46 | 64.45 | 55.32 | <ins>36.90</ins> | <ins>80.85</ins> | 67.99 |
| **CSSAM** | **85.04** | **81.35** | **77.10** | **68.62** | **45.96** | **82.86** | **77.47** |

### RRSIS-D测试集

RRSIS-D和RefSegRS上的对比方法结果取自各方法论文。

| 方法 | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 | oIoU | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CMPC](https://openaccess.thecvf.com/content_CVPR_2020/html/Huang_Referring_Image_Segmentation_via_Cross-Modal_Progressive_Comprehension_CVPR_2020_paper.html) · [代码](https://github.com/spyflying/CMPC-Refseg) | 55.83 | 47.40 | 36.94 | 25.45 | 9.19 | 69.22 | 49.24 |
| [CMPC+](https://doi.org/10.1109/TPAMI.2021.3079993) · [代码](https://github.com/spyflying/CMPC-Refseg) | 57.65 | 47.51 | 36.97 | 24.33 | 7.78 | 68.64 | 50.24 |
| [LAVT](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html) · [代码](https://github.com/yz93/LAVT-RIS) | 66.93 | 60.99 | 51.71 | 39.79 | 23.99 | 76.58 | 59.05 |
| [RMSIN](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html) · [代码](https://github.com/Lsan2401/RMSIN) | 71.96 | 65.76 | 55.16 | 42.03 | 25.02 | 76.50 | 62.27 |
| [FIANet](https://doi.org/10.1109/TGRS.2024.3522293) · [代码](https://github.com/Shaosifan/FIANet) | 74.46 | 66.96 | 56.31 | 42.83 | 24.13 | 76.91 | 64.01 |
| [RSRefSeg-l](https://doi.org/10.1109/IGARSS55030.2025.11243338) · [代码](https://github.com/KyanChen/RSRefSeg) | 74.49 | 68.33 | <ins>58.73</ins> | <ins>48.50</ins> | <ins>30.80</ins> | 77.24 | 64.67 |
| [HTVG](https://doi.org/10.1016/j.patcog.2026.113579) | 75.21 | <ins>69.03</ins> | 57.45 | 43.92 | 24.96 | 77.85 | 64.82 |
| [SBANet](https://doi.org/10.1016/j.isprsjprs.2025.05.014) | <ins>75.91</ins> | — | 57.05 | — | 25.38 | **79.22** | <ins>65.52</ins> |
| [DiffRIS](https://doi.org/10.1016/j.fmre.2025.11.017) | 71.79 | — | 54.64 | — | 26.46 | 76.05 | 62.19 |
| **CSSAM** | **79.26** | **75.18** | **68.97** | **57.25** | **33.78** | <ins>77.90</ins> | **70.97** |

### RefSegRS测试集

| 方法 | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 | oIoU | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| [LAVT](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html) · [代码](https://github.com/yz93/LAVT-RIS) | 70.23 | 55.53 | 30.05 | 14.42 | 4.07 | 76.21 | 57.30 |
| [RMSIN](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html) · [代码](https://github.com/Lsan2401/RMSIN) | 71.60 | 55.97 | 31.87 | 11.72 | 1.93 | 71.73 | 57.78 |
| [FIANet](https://doi.org/10.1109/TGRS.2024.3522293) · [代码](https://github.com/Shaosifan/FIANet) | **84.09** | <ins>77.05</ins> | 61.86 | <ins>33.41</ins> | 7.10 | 78.32 | 68.67 |
| [HTVG](https://doi.org/10.1016/j.patcog.2026.113579) | <ins>83.60</ins> | 76.06 | <ins>63.02</ins> | 32.58 | 7.26 | **80.12** | <ins>68.81</ins> |
| [SBANet](https://doi.org/10.1016/j.isprsjprs.2025.05.014) | 77.02 | — | 44.15 | — | <ins>8.97</ins> | <ins>79.86</ins> | 62.73 |
| [DiffRIS](https://doi.org/10.1016/j.fmre.2025.11.017) | 74.57 | 64.56 | 46.51 | 24.49 | 5.78 | 76.18 | 62.38 |
| **CSSAM** | 83.49 | **78.21** | **67.80** | **51.51** | **24.99** | 79.17 | **73.24** |
