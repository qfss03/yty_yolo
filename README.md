# 🚀 YOLO11 _TDM项目

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1+-orange.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-AGPL%203.0-red.svg)](https://opensource.org/licenses/AGPL-3.0)

基于 Ultralytics YOLO11 的改进版本，集成了多种先进的计算机视觉技术和深度学习优化方法，专门针对目标检测任务进行了性能提升和功能扩展。

## 📋 详细目录

- [📖 项目概述](#项目概述)
- [✨ 主要特性](#主要特性)
  - [🏗️ 模型架构创新](#模型架构创新)
  - [🔧 工具链完善](#工具链完善)  
  - [📊 评估体系](#评估体系)
- [🛠️ 环境要求](#环境要求)
  - [硬件要求](#硬件要求)
  - [软件环境](#软件环境)
  - [依赖包](#依赖包)
- [📥 安装指南](#安装指南)
- [📁 项目结构](#项目结构)
  - [🏗️ Ultralytics 核心库](#ultralytics-核心库)
    - [模型定义 (models/)](#模型定义)
    - [神经网络组件 (nn/)](#神经网络组件)
    - [训练引擎 (engine/)](#训练引擎)
    - [数据处理 (data/)](#数据处理)
    - [配置文件 (cfg/)](#配置文件)
    - [工具函数 (utils/)](#工具函数)
    - [解决方案 (solutions/)](#解决方案)
    - [目标跟踪 (trackers/)](#目标跟踪)
  - [📊 可视化分析工具 (plot/)](#可视化分析工具)
    - [有效感受野分析](#有效感受野分析)
    - [热力图生成](#热力图生成)
    - [训练结果可视化](#训练结果可视化)
    - [模型对比分析](#模型对比分析)
    - [真实vs预测对比](#真实vs预测对比)
  - [🧪 实验结果 (runs/)](#实验结果)
    - [训练实验 (train/)](#训练实验)
    - [验证结果 (val/)](#验证结果)
    - [检测结果 (detect/)](#检测结果)
    - [感受野分析 (erf/)](#感受野分析)
  - [🔧 辅助工具 (others/)](#辅助工具)
  - [📊 数据集 (RMOyolov8/)](#数据集)
  - [🐳 容器化 (docker/)](#容器化)
  - [📚 文档 (docs/)](#文档)
- [🚀 快速开始](#快速开始)
- [🏗️ 核心功能](#核心功能)
- [🧠 模型架构](#模型架构)
  - [改进模块详解](#改进模块详解)
  - [网络配置文件](#网络配置文件)
- [📊 数据集支持](#数据集支持)
- [⚙️ 实验配置](#实验配置)
- [💡 使用示例](#使用示例)
- [📈 结果可视化](#结果可视化)
- [🔍 性能对比](#性能对比)
- [📱 部署支持](#部署支持)
- [❓ 常见问题](#常见问题)
- [🤝 贡献指南](#贡献指南)
- [📞 联系方式](#联系方式)
- [📄 许可证](#许可证)
- [🙏 致谢](#致谢)
- [📚 引用](#引用)

---

### 🗂️ **子目录详细说明**
- 📖 [Ultralytics 核心库详解](ultralytics/redme.md) - 完整的框架代码说明
- 📊 [可视化工具详解](plot/redme.md) - 分析和可视化工具使用指南  
- 🧪 [实验结果详解](runs/redme.md) - 训练和验证结果管理

---

## 📖 项目概述

本项目是对 Ultralytics YOLO11 的深度改进和扩展，主要包含以下创新：

- **改进的网络架构**: 集成了多种先进的注意力机制和特征融合方法
- **增强的训练策略**: 优化的超参数配置和训练流程
- **全面的评估工具**: 完整的模型分析、性能测试和可视化工具
- **多模型对比**: 支持多种YOLO变体的性能对比分析
- **实用的部署工具**: 模型转换、推理优化和部署支持

## ✨ 主要特性

### 🏗️ 模型架构创新
- **C2PSA-Mona**: 集成位置敏感注意力机制的改进模块
- **C2TSSA**: 时空分离注意力机制
- **DYT (Dynamic Token)**: 动态令牌处理机制
- **多尺度特征融合**: 优化的特征金字塔网络

### 🔧 工具链完善
- **自动化训练**: 智能超参数调整和模型选择
- **性能分析**: FLOPs、参数量、内存使用和推理速度分析
- **可视化工具**: 热力图、特征图、训练曲线可视化
- **模型对比**: 多模型性能对比和消融实验

### 📊 评估体系
- **全面的指标**: mAP@0.5、mAP@0.5:0.95、精确率、召回率
- **速度测试**: FPS、内存占用、GPU利用率
- **实用性评估**: 模型大小、部署友好度

## 🛠️ 环境要求

### 硬件要求
- **GPU**: NVIDIA GeForce RTX 4060 或以上 (推荐8GB+ 显存)
- **CPU**: 16核心以上 (推荐32 vCPU)
- **内存**: 16GB+ RAM
- **存储**: 50GB+ 可用空间

### 软件环境
- **操作系统**: Windows 11 / Ubuntu 18.04+
- **Python**: 3.8+
- **CUDA**: 11.8+
- **cuDNN**: 9.0+

### 依赖包
```
torch>=2.7.1
ultralytics>=8.0.0
numpy>=1.21.0
opencv-python>=4.5.0
matplotlib>=3.5.0
seaborn>=0.11.0
prettytable>=3.0.0
tqdm>=4.62.0
```

## 📥 安装指南

### 1. 克隆项目
```bash
git clone https://github.com/your-username/ultralytics-yolo11.git
cd ultralytics-yolo11
```

### 2. 创建虚拟环境
```bash
# 使用 conda
conda create -n yolo11 python=3.9
conda activate yolo11

# 或使用 venv
python -m venv yolo11
# Windows
yolo11\Scripts\activate
# Linux/Mac
source yolo11/bin/activate
```

### 3. 安装依赖
```bash
pip install -r requirements.txt
# 或者
pip install -e .
```

### 4. 验证安装
```bash
python -c "import ultralytics; print('安装成功!')"
```

## 📁 项目结构

```
ultralytics-yolo11-main/
├── 📄 README.md                        # 项目主要说明文档
├── 📄 pyproject.toml                   # 项目配置文件
├── 📄 CITATION.cff                     # 引用信息文件
├── 📄 proposed_model.py                # 改进模型训练脚本
├── 📄 contrast_model.py                # 模型对比分析脚本
├── 📄 experiment_config_report.txt     # 实验配置报告
├── 📄 yolo11n.pt                       # 预训练模型权重
├── 📓 shiyanpeizhi.ipynb              # 实验配置Jupyter笔记本
├── 📓 shujuji.ipynb                   # 数据集分析Jupyter笔记本
│
├── 📂 ultralytics/                     # 🏗️ 核心框架代码 [详细说明](ultralytics/redme.md)
│   ├── __init__.py                     # 主入口文件，定义版本和核心导入
│   ├── 📂 assets/                      # 静态资源文件
│   │   ├── bus.jpg                    # 示例图片 - 公交车
│   │   └── zidane.jpg                 # 示例图片 - 齐达内
│   ├── 📂 cfg/                         # 配置文件目录
│   │   ├── default.yaml               # 默认配置参数
│   │   ├── 📂 models/11/              # YOLO11 模型配置目录
│   │   │   ├── yolo11.yaml                      # 标准 YOLO11 配置
│   │   │   ├── yolo11-Mona.yaml                # YOLO11 + Mona 模块
│   │   │   ├── yolo11-C2PSA_Mona.yaml          # YOLO11 + C2PSA + Mona
│   │   │   ├── yolo11-C2TSSA.yaml              # YOLO11 + C2TSSA 注意力
│   │   │   ├── yolo11-C2TSSA-DYT.yaml          # YOLO11 + C2TSSA + DYT
│   │   │   ├── yolo11-C2TSSA-DYT-Mona.yaml     # 完整改进版本
│   │   │   ├── yolo11-DYT.yaml                 # YOLO11 + DYT 模块
│   │   │   ├── yolo11-DYT-Mona.yaml            # YOLO11 + DYT + Mona
│   │   │   ├── yolo11-Mona-ablation.yaml       # Mona 消融研究配置
│   │   │   ├── yolo12.yaml, yolo13.yaml        # 后续版本配置
│   │   │   └── yolo5.yaml, yolo8.yaml          # 历史版本配置
│   │   ├── 📂 solutions/              # 解决方案配置文件
│   │   └── 📂 trackers/               # 跟踪器配置文件
│   ├── 📂 data/                        # 数据处理模块
│   │   ├── annotator.py               # 数据标注工具
│   │   ├── augment.py                 # 数据增强策略
│   │   ├── base.py, build.py          # 数据集基类和构建器
│   │   ├── converter.py               # 数据格式转换工具
│   │   ├── dataset.py, loaders.py     # 数据集加载器
│   │   ├── 📂 explorer/               # 数据探索和可视化工具
│   │   │   ├── explorer.py           # 主要探索功能
│   │   │   ├── utils.py              # 探索器工具函数
│   │   │   └── 📂 gui/               # 图形用户界面
│   │   └── 📂 scripts/                # 数据处理脚本集合
│   ├── 📂 engine/                      # 训练和推理引擎
│   │   ├── exporter.py                # 模型导出器 (ONNX, TensorRT等)
│   │   ├── model.py                   # 模型基类定义
│   │   ├── predictor.py               # 预测推理引擎
│   │   ├── results.py                 # 结果处理和格式化
│   │   ├── trainer.py                 # 训练引擎核心
│   │   ├── tuner.py                   # 超参数调优工具
│   │   └── validator.py               # 模型验证评估器
│   ├── 📂 hub/                         # Ultralytics Hub 云端集成
│   ├── 📂 models/                      # 模型定义和实现
│   │   ├── 📂 yolo/                   # YOLO 系列模型
│   │   │   ├── detect/               # 目标检测模型
│   │   │   ├── classify/             # 图像分类模型
│   │   │   ├── segment/              # 实例分割模型
│   │   │   ├── pose/                 # 姿态估计模型
│   │   │   ├── obb/                  # 有向边界框检测
│   │   │   └── world/                # YOLOWorld 开放词汇检测
│   │   ├── 📂 sam/                    # Segment Anything Model
│   │   ├── 📂 fastsam/                # Fast SAM 快速分割模型
│   │   ├── 📂 rtdetr/                 # RT-DETR 实时检测Transformer
│   │   ├── 📂 nas/                    # Neural Architecture Search
│   │   └── 📂 utils/                  # 模型工具函数
│   ├── 📂 nn/                          # 神经网络组件库
│   │   ├── autobackend.py             # 自动推理后端选择
│   │   ├── tasks.py                   # 任务定义和配置
│   │   ├── 📂 backbone/               # 骨干网络实现
│   │   ├── 📂 extra_modules/          # 改进模块 (Mona, DYT, C2TSSA等)
│   │   └── 📂 modules/                # 基础神经网络模块
│   │       ├── activation.py         # 激活函数集合
│   │       ├── block.py              # 基础网络块结构
│   │       ├── conv.py               # 卷积层实现
│   │       ├── head.py               # 检测头实现
│   │       ├── transformer.py        # Transformer组件
│   │       └── utils.py              # 网络工具函数
│   ├── 📂 solutions/                   # 应用解决方案模块
│   │   ├── ai_gym.py                  # AI健身房应用
│   │   ├── analytics.py               # 视频分析工具
│   │   ├── distance_calculation.py    # 距离测量
│   │   ├── heatmap.py                 # 热力图生成
│   │   ├── object_counter.py          # 目标计数器
│   │   ├── parking_management.py      # 智能停车管理
│   │   ├── queue_management.py        # 队列管理系统
│   │   ├── speed_estimation.py        # 速度估算
│   │   └── streamlit_inference.py     # Streamlit推理界面
│   ├── 📂 trackers/                    # 目标跟踪器
│   │   ├── basetrack.py               # 跟踪算法基类
│   │   ├── bot_sort.py                # BoT-SORT 跟踪器
│   │   ├── byte_tracker.py            # ByteTracker 跟踪器
│   │   ├── track.py                   # 跟踪主控制器
│   │   └── 📂 utils/                  # 跟踪工具函数
│   └── 📂 utils/                       # 核心工具函数库
│       ├── atss.py                    # ATSS标签分配算法
│       ├── autobatch.py               # 自动批量大小调整
│       ├── benchmarks.py              # 性能基准测试
│       ├── checks.py                  # 环境和依赖检查
│       ├── dist.py                    # 分布式训练工具
│       ├── downloads.py               # 模型和数据下载
│       ├── files.py                   # 文件操作工具
│       ├── loss.py                    # 损失函数实现
│       ├── metrics.py                 # 评估指标计算
│       ├── ops.py                     # 基础操作函数
│       ├── plotting.py                # 结果绘图工具
│       ├── torch_utils.py             # PyTorch工具函数
│       └── 📂 callbacks/              # 训练回调函数
│
├── 📂 plot/                            # 📊 可视化分析工具集 [详细说明](plot/redme.md)
│   ├── get_model_erf.py               # 有效感受野(ERF)分析工具
│   ├── heatmap.py                     # Grad-CAM 热力图生成器
│   ├── heatmap_grid.py                # 网格热力图可视化
│   ├── map0.5_train.py                # mAP@0.5训练曲线对比
│   ├── plot_result.py                 # 单实验结果可视化
│   ├── huizong87.py                   # 多实验汇总对比工具
│   ├── truthjiance.py                 # 真实vs预测结果对比
│   ├── 📂 result/                     # 热力图分析结果存储
│   ├── 📂 result1/, result2/, result3/ # 额外结果存储目录
│   ├── 📂 truthvspredict/             # 真实vs预测对比图存储
│   │   ├── *_ground_truth.jpg        # 真实标签图像
│   │   ├── *_YOLO11-C2TSSA-DYT-Mona.jpg # 改进模型预测
│   │   └── *_yolo*.jpg               # 其他模型版本预测结果
│   └── truthvspredict_combined.jpg    # 合并对比结果
│
├── 📂 runs/                            # 🧪 实验结果目录 [详细说明](runs/redme.md)
│   ├── flops_analysis_yolo11n.txt     # YOLO11n 模型 FLOPs 分析报告
│   ├── 📂 train/                      # 训练实验结果
│   │   ├── exp/, exp2/, ..., exp21/   # 各个训练实验目录
│   │   └── exp21/ (最新实验)
│   │       ├── args.yaml             # 训练参数配置
│   │       ├── events.out.tfevents.* # TensorBoard事件文件
│   │       ├── labels.jpg            # 训练数据标签分布
│   │       └── 📂 weights/           # 训练权重文件
│   ├── 📂 val/                        # 验证实验结果
│   │   ├── exp/, exp2/, ..., exp22/   # 各个验证实验目录
│   │   └── exp21/ (对应训练实验)
│   │       ├── confusion_matrix*.png  # 混淆矩阵图
│   │       ├── F1_curve.png          # F1分数曲线
│   │       ├── PR_curve.png          # 精确率-召回率曲线
│   │       ├── paper_data.txt        # 论文数据统计
│   │       ├── predictions.json      # 预测结果JSON
│   │       └── val_batch*_*.jpg      # 验证批次可视化
│   ├── 📂 detect/                     # 检测推理结果
│   │   ├── val/, val2/               # 不同验证集检测结果
│   └── 📂 erf/                        # 有效感受野分析结果
│       └── erf_heatmap.png           # ERF热力图可视化
│
├── 📂 others/                          # 🔧 辅助工具脚本
│   ├── train.py                       # 标准训练脚本
│   ├── val.py                         # 标准验证脚本
│   ├── detect.py                      # 标准检测脚本
│   ├── get_FPS.py                     # 模型FPS性能测试
│   ├── get_all_yaml_param_and_flops.py # YAML配置参数和FLOPs分析
│   ├── main_profile.py                # 模型性能分析工具
│   ├── main_jilu.py                   # 训练记录工具
│   ├── lianxi_main.py                 # 练习和测试脚本
│   └── YTY_README.md                  # 详细使用说明文档
│
├── 📂 RMOyolov8/                       # 📊 RMO海洋目标数据集
│   ├── data.yaml                      # 数据集配置文件
│   ├── README.dataset.txt             # 数据集说明文档
│   ├── README.roboflow.txt            # Roboflow数据源说明
│   ├── RMOyoloV8 数据集介绍.md         # 中文数据集介绍
│   ├── RMOyolov8.zip                  # 压缩数据集包
│   ├── � plotzhanshi.ipynb          # 数据可视化展示笔记本
│   ├── 📓 shujuzengqiang.ipynb       # 数据增强策略笔记本
│   ├── �📂 train/                      # 训练集图像和标签
│   ├── 📂 train_augmented/            # 增强后的训练集
│   ├── 📂 valid/                      # 验证集图像和标签
│   └── 📂 test/                       # 测试集图像和标签
│       └── labels.cache              # 标签缓存文件
│
├── � docker/                          # 🐳 Docker容器化配置
│   ├── Dockerfile                     # 标准Docker镜像
│   ├── Dockerfile-arm64               # ARM64架构镜像
│   ├── Dockerfile-conda               # Conda环境镜像
│   ├── Dockerfile-cpu                 # CPU版本镜像
│   ├── Dockerfile-jetson-jetpack4     # Jetson JetPack 4.x镜像
│   ├── Dockerfile-jetson-jetpack5     # Jetson JetPack 5.x镜像
│   ├── Dockerfile-jetson-jetpack6     # Jetson JetPack 6.x镜像
│   ├── Dockerfile-python              # Python基础镜像
│   └── Dockerfile-runner              # CI/CD运行镜像
│
├── 📂 docs/                            # 📚 文档目录
│   ├── build_docs.py                 # 文档构建脚本
│   ├── build_reference.py            # API参考文档构建
│   ├── mkdocs_github_authors.yaml    # GitHub作者配置
│   ├── 📂 en/                         # 英文文档
│   │   ├── index.md                  # 主页文档
│   │   ├── quickstart.md             # 快速开始指南
│   │   ├── 📂 datasets/              # 数据集文档
│   │   ├── 📂 guides/                # 使用指南
│   │   ├── 📂 models/                # 模型说明文档
│   │   ├── 📂 modes/                 # 模式说明文档
│   │   └── 📂 reference/             # API参考文档
│   └── 📂 overrides/                  # 文档主题覆盖文件
│
├── 📂 result/                          # 📈 额外结果存储目录
└── 📂 __pycache__/                     # Python缓存文件目录
    ├── main.cpython-312-pytest-8.4.1.pyc
    ├── test_*.cpython-312-pytest-8.4.1.pyc
    └── ...
```

### 🏗️ Ultralytics 核心库

Ultralytics 核心库包含了完整的YOLO11框架实现，提供了从模型定义到训练推理的全套功能。[查看详细说明](ultralytics/redme.md)

#### 模型定义
- **YOLO系列**: 支持YOLOv5、YOLOv8、YOLO11等多个版本
- **分割模型**: SAM、FastSAM等先进分割算法  
- **检测Transformer**: RT-DETR实时检测模型
- **架构搜索**: NAS神经架构搜索支持

#### 神经网络组件
- **基础模块**: 卷积层、激活函数、网络块
- **改进模块**: Mona、C2PSA、C2TSSA、DYT等创新组件
- **注意力机制**: 多种先进注意力机制实现
- **特征融合**: 优化的特征金字塔网络

#### 训练引擎
- **多任务支持**: 检测、分割、分类、姿态估计
- **分布式训练**: 多GPU和多节点训练支持
- **自动调优**: 超参数自动搜索和优化
- **模型导出**: ONNX、TensorRT等多格式支持

#### 数据处理
- **数据加载**: 高效的数据加载和预处理管道
- **数据增强**: 丰富的数据增强策略
- **格式转换**: 支持多种数据集格式转换
- **可视化**: 数据集分析和可视化工具

### 📊 可视化分析工具

完整的YOLO11模型分析和结果可视化工具集。[查看详细说明](plot/redme.md)

#### 有效感受野分析
- **ERF计算**: 模型有效感受野定量分析
- **热力图生成**: 感受野可视化热力图
- **多层分析**: 不同网络层的感受野对比

#### 热力图生成  
- **Grad-CAM**: 8种不同的CAM算法支持
- **注意力可视化**: 模型关注区域高亮显示
- **批量处理**: 支持大规模图像批量分析

#### 训练结果可视化
- **损失曲线**: 训练和验证损失变化趋势
- **指标曲线**: mAP、精确率、召回率变化
- **学习率调度**: 学习率变化可视化

#### 模型对比分析
- **多实验对比**: 支持9个主要实验的性能对比
- **消融研究**: 不同模块效果对比分析
- **基准测试**: 与其他YOLO版本的性能对比

### 🧪 实验结果

完整的实验管理和结果存储系统。[查看详细说明](runs/redme.md)

#### 训练实验
- **21个训练实验**: 从基础到改进的完整实验序列
- **权重管理**: 自动保存最佳和最终权重
- **日志记录**: 详细的训练日志和TensorBoard支持

#### 验证结果
- **性能评估**: 完整的模型性能评估报告
- **可视化结果**: 混淆矩阵、PR曲线等图表
- **预测分析**: 详细的预测结果和错误分析

#### 检测结果
- **推理输出**: 模型在测试集上的检测结果
- **可视化展示**: 检测框和置信度可视化
- **批量推理**: 支持大规模图像批量检测

#### 神经网络组件
- **基础模块**: 卷积层、激活函数、网络块
- **改进模块**: Mona、C2PSA、C2TSSA、DYT等创新组件
- **注意力机制**: 多种先进注意力机制实现
- **特征融合**: 优化的特征金字塔网络

#### 训练引擎
- **多任务支持**: 检测、分割、分类、姿态估计
- **分布式训练**: 多GPU和多节点训练支持
- **自动调优**: 超参数自动搜索和优化
- **模型导出**: ONNX、TensorRT等多格式支持

#### 数据处理
- **数据加载**: 高效的数据加载和预处理管道
- **数据增强**: 丰富的数据增强策略
- **格式转换**: 支持多种数据集格式转换
- **可视化**: 数据集分析和可视化工具

### � 可视化分析工具

完整的YOLO11模型分析和结果可视化工具集。[查看详细说明](plot/redme.md)

#### 有效感受野分析
- **ERF计算**: 模型有效感受野定量分析
- **热力图生成**: 感受野可视化热力图
- **多层分析**: 不同网络层的感受野对比

#### 热力图生成  
- **Grad-CAM**: 8种不同的CAM算法支持
- **注意力可视化**: 模型关注区域高亮显示
- **批量处理**: 支持大规模图像批量分析

#### 训练结果可视化
- **损失曲线**: 训练和验证损失变化趋势
- **指标曲线**: mAP、精确率、召回率变化
- **学习率调度**: 学习率变化可视化

#### 模型对比分析
- **多实验对比**: 支持9个主要实验的性能对比
- **消融研究**: 不同模块效果对比分析
- **基准测试**: 与其他YOLO版本的性能对比

### 🧪 实验结果

完整的实验管理和结果存储系统。[查看详细说明](runs/redme.md)

#### 训练实验
- **21个训练实验**: 从基础到改进的完整实验序列
- **权重管理**: 自动保存最佳和最终权重
- **日志记录**: 详细的训练日志和TensorBoard支持

#### 验证结果
- **性能评估**: 完整的模型性能评估报告
- **可视化结果**: 混淆矩阵、PR曲线等图表
- **预测分析**: 详细的预测结果和错误分析

#### 检测结果
- **推理输出**: 模型在测试集上的检测结果
- **可视化展示**: 检测框和置信度可视化
- **批量推理**: 支持大规模图像批量检测

### 1. 模型训练
```python
from ultralytics import YOLO

# 加载模型
model = YOLO('ultralytics/cfg/models/11/yolo11-Mona.yaml')

# 开始训练
results = model.train(
    data='RMOyolov8/data.yaml',
    epochs=300,
    imgsz=640,
    batch=16,
    device='0'
)
```

### 2. 模型验证
```python
# 验证模型性能
results = model.val(data='RMOyolov8/data.yaml')
print(f"mAP@0.5: {results.box.map50:.3f}")
print(f"mAP@0.5:0.95: {results.box.map:.3f}")
```

### 3. 目标检测
```python
# 推理检测
results = model('path/to/image.jpg')
results[0].show()  # 显示结果
```

### 4. 模型分析
```bash
# 分析模型参数和FLOPs
python others/main_profile.py

# 测试模型FPS
python others/get_FPS.py

# 生成热力图
python plot/heatmap.py
```

## 🏗️ 核心功能

### 1. 改进模型训练
- **proposed_model.py**: 实现改进的YOLO11模型训练
- **contrast_model.py**: 多模型性能对比分析
- 支持自定义网络架构和超参数配置

### 2. 性能分析工具
- **参数分析**: 模型大小、FLOPs计算
- **速度测试**: FPS、内存使用、GPU利用率
- **精度评估**: mAP、精确率、召回率

### 3. 可视化系统
- **训练曲线**: 损失函数、指标变化可视化
- **特征图热力图**: 模型关注区域分析
- **检测结果展示**: 边界框、置信度可视化

### 4. 模型部署
- **格式转换**: 支持ONNX、TensorRT等格式
- **量化优化**: 模型压缩和推理加速
- **批量推理**: 高效的批处理检测

## 🧠 模型架构

### 改进模块详解

本项目基于YOLO11基础架构，集成了以下创新模块：

#### 1. **C2PSA-Mona模块** (`yolo11-C2PSA_Mona.yaml`)
- 🎯 **位置敏感注意力机制**: 增强模型对目标位置的感知能力
- 📈 **空间特征表示**: 提升模型对空间关系的理解
- 🔍 **小目标检测**: 显著改善小目标检测精度
- ⚡ **计算效率**: 在保持性能的同时优化计算复杂度

#### 2. **C2TSSA模块** (`yolo11-C2TSSA.yaml`)
- ⏰ **时空分离注意力**: 独立处理时间和空间维度的信息
- 🔄 **特征融合优化**: 改进多尺度特征融合过程
- 💡 **计算复杂度降低**: 通过分离处理减少计算负载
- 🎨 **特征表达增强**: 提升模型的特征表达能力

#### 3. **DYT (Dynamic Token)机制** (`yolo11-DYT.yaml`)
- 🔀 **动态令牌处理**: 根据输入自适应调整处理策略
- 🧠 **自适应特征选择**: 智能选择最重要的特征信息
- 🌐 **泛化能力提升**: 提高模型在不同场景下的适应性
- 🎯 **注意力优化**: 动态分配注意力权重

#### 4. **组合改进版本**
- **C2TSSA-DYT** (`yolo11-C2TSSA-DYT.yaml`): 时空注意力 + 动态令牌
- **DYT-Mona** (`yolo11-DYT-Mona.yaml`): 动态令牌 + Mona优化
- **C2TSSA-DYT-Mona** (`yolo11-C2TSSA-DYT-Mona.yaml`): 全功能集成版本

### 网络配置文件

| 配置文件 | 主要改进 | 适用场景 | 性能特点 |
|---------|---------|---------|---------|
| `yolo11.yaml` | 基础版本 | 基准测试 | 均衡性能 |
| `yolo11-Mona.yaml` | Mona优化 | 通用检测 | 精度提升 |
| `yolo11-C2PSA_Mona.yaml` | 位置敏感注意力 | 密集目标 | 位置精确 |
| `yolo11-C2TSSA.yaml` | 时空分离注意力 | 视频分析 | 时空建模 |
| `yolo11-DYT.yaml` | 动态令牌 | 复杂场景 | 自适应性强 |
| `yolo11-C2TSSA-DYT-Mona.yaml` | 全功能集成 | 高性能需求 | 最佳精度 |

### 架构优化策略

#### 🔧 **特征提取优化**
- 多尺度特征金字塔网络改进
- 跨层特征融合机制增强
- 感受野自适应调整

#### 🎯 **检测头改进** 
- 解耦检测头设计
- 多尺度预测融合
- 损失函数优化

#### ⚡ **效率提升**
- 模型剪枝和量化支持
- 推理加速优化
- 内存使用优化

### 实验配置对比

基于21个训练实验(exp1-exp21)的系统性改进：

- **exp1-5**: 基础架构优化实验
- **exp6-10**: 注意力机制改进实验 (C2PSA, C2TSSA)  
- **exp11-15**: 动态特征融合模块实验 (DYT)
- **exp16-21**: MONA模块集成和组合优化实验

每个配置都经过充分的消融实验验证，确保改进的有效性。

## 📊 数据集支持

### RMO数据集
项目包含了RMO (Robot Maritime Objects) 数据集：
- **训练集**: 高质量标注的海洋目标图像
- **验证集**: 用于模型性能评估
- **测试集**: 最终模型测试

### 数据格式
- 支持YOLO格式标注
- 自动数据增强
- 多尺度训练支持

### 自定义数据集
```yaml
# data.yaml 配置示例
path: /path/to/dataset
train: train/images
val: val/images
test: test/images

nc: 80  # 类别数量
names: ['class1', 'class2', ...]  # 类别名称
```

## ⚙️ 实验配置

### 硬件配置
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB)
- **CPU**: AMD64 Family (32 vCPU, 16物理核心)
- **内存**: 15.7 GB RAM
- **存储**: 高速SSD

### 软件环境
- **PyTorch**: 2.7.1+cu118
- **CUDA**: 11.8
- **Python**: 3.12.11
- **cuDNN**: 90100

### 训练设置
```yaml
# 默认训练配置
epochs: 300
batch_size: 16
img_size: 640
learning_rate: 0.01
momentum: 0.937
weight_decay: 0.0005
```

## 💡 使用示例

### 1. 基础训练
```python
from ultralytics import YOLO

# 创建模型
model = YOLO('ultralytics/cfg/models/11/yolo11-Mona.yaml')

# 训练模型
model.train(
    data='RMOyolov8/data.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    name='yolo11_mona_exp1'
)
```

### 2. 模型对比
```python
# 运行模型对比脚本
python contrast_model.py

# 支持的模型类型:
# - yolo11.yaml (基础版本)
# - yolo11-Mona.yaml (Mona改进)
# - yolo11-C2PSA_Mona.yaml (C2PSA+Mona)
# - yolo11-C2TSSA.yaml (C2TSSA改进)
```

### 3. 性能分析
```python
# 分析模型参数和计算量
python others/main_profile.py

# 测试模型推理速度
python others/get_FPS.py

# 生成详细报告
python others/get_all_yaml_param_and_flops.py
```

### 4. 结果可视化
```python
# 绘制训练结果
python plot/plot_result.py

# 生成热力图
python plot/heatmap.py

# 分析有效感受野
python plot/get_model_erf.py
```

## 📈 结果可视化

### 训练曲线
- 损失函数变化趋势
- mAP指标变化
- 学习率调度可视化

### 热力图分析
- 模型关注区域可视化
- 特征激活强度分析
- 不同层级特征对比

### 检测结果展示
- 边界框绘制
- 置信度标注
- 类别标签显示

### 性能对比图表
- 不同模型精度对比
- 速度vs精度权衡分析
- 参数量vs性能对比

## 🔍 性能对比

### 模型性能表格
| 模型 | mAP@0.5 | mAP@0.5:0.95 | 参数量(M) | FLOPs(G) | FPS | 模型大小(MB) |
|------|---------|--------------|-----------|----------|-----|-------------|
| YOLO11n | 0.XXX | 0.XXX | X.X | X.X | XXX | XX.X |
| YOLO11-Mona | 0.XXX | 0.XXX | X.X | X.X | XXX | XX.X |
| YOLO11-C2PSA | 0.XXX | 0.XXX | X.X | X.X | XXX | XX.X |
| YOLO11-DYT | 0.XXX | 0.XXX | X.X | X.X | XXX | XX.X |

*注: 具体数值请运行实验获取*

### 改进效果
- **精度提升**: 相比基础YOLO11提升X.X% mAP
- **速度优化**: 推理速度提升X%
- **模型压缩**: 参数量减少X%

## 📱 部署支持

### 模型导出
```python
# 导出ONNX格式
model.export(format='onnx')

# 导出TensorRT格式
model.export(format='engine')

# 导出OpenVINO格式
model.export(format='openvino')
```

### 推理优化
- **批量推理**: 支持多图像并行处理
- **混合精度**: FP16推理加速
- **模型量化**: INT8量化部署

## ❓ 常见问题

### Q1: 显存不足如何解决？
**A**: 
- 减少batch_size
- 降低图像尺寸
- 使用梯度累积
- 启用混合精度训练

### Q2: 训练速度慢怎么办？
**A**:
- 使用多GPU训练
- 调整num_workers
- 使用SSD存储数据
- 优化数据加载Pipeline

### Q3: 如何选择合适的模型？
**A**:
- 精度优先: 选择C2PSA-Mona版本
- 速度优先: 选择基础YOLO11版本
- 平衡考虑: 选择DYT改进版本

### Q4: 自定义数据集如何配置？
**A**:
1. 准备YOLO格式标注
2. 修改data.yaml文件
3. 调整类别数量和名称
4. 检查数据路径正确性

## 🤝 贡献指南

### 贡献方式
1. Fork项目仓库
2. 创建功能分支
3. 提交代码更改
4. 发起Pull Request

### 开发规范
- 遵循PEP8代码风格
- 添加必要的注释
- 编写单元测试
- 更新文档说明

### 问题反馈
- 通过GitHub Issues报告问题
- 提供详细的错误信息
- 包含复现步骤
- 附上环境配置信息

## 📞 联系方式

- **项目维护者**: [Your Name]
- **邮箱**: your.email@example.com
- **GitHub**: https://github.com/your-username/ultralytics-yolo11

## 📄 许可证

本项目遵循 [AGPL-3.0 许可证](LICENSE)。

## 🙏 致谢

- 感谢 [Ultralytics](https://github.com/ultralytics/ultralytics) 提供的优秀基础框架
- 感谢开源社区的贡献和支持
- 感谢所有使用和改进本项目的研究者们

## 📚 引用

如果本项目对您的研究有帮助，请考虑引用：

```bibtex
@software{ultralytics_yolo11_improved,
  title = {Ultralytics YOLO11 Improved Version},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/your-username/ultralytics-yolo11}
}
```

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给它一个Star！⭐**

[📖 文档](https://docs.ultralytics.com) | [🚀 快速开始](#快速开始) | [💬 社区](https://github.com/your-username/ultralytics-yolo11/discussions) | [🐛 问题反馈](https://github.com/your-username/ultralytics-yolo11/issues)

</div>
