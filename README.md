# KTT: DOTO-Tracker 3D Multi-Object Tracking Framework

## Overview

KTT (KITTI Tracking Toolkit) 是基于 DOTO-Tracker 算法的三维多目标跟踪框架，专为 KITTI 数据集设计。该框架实现了创新的 DOTO (Distance and Overlap based Tracking Optimization) 数据关联算法，结合了多种先进技术以提高跟踪性能。

## Core Features

### 1. Noise Scale Adaptive (NSA) Kalman Filter
- 基于检测置信度的自适应噪声缩放
- 优良的状态估计精度
- 适用于复杂场景下的三维物体跟踪

### 2. Enhanced Data Association
- 融合多种距离度量的鲁棒关联算法：
  - 鸟瞰图交并比 (BEV-IOU)
  - 检测与跟踪中心的欧氏距离
  - 基于状态不确定性的马氏距离
- 

### 3. Prediction Preservation Mechanism
- 增强的轨迹管理
- 临时遮挡的鲁棒处理
- 提高跟踪连续性

### 项目结构

```
├── DOTO_libs/            # 核心库文件夹
├── utils/                # 工具函数集合
├── DOTO_tracker.py       # DOTO跟踪器主文件
├── DOTO_kalman_filter.py # NSA卡尔曼滤波实现
├── main.py               # 主入口文件
├── requirements.txt      # 依赖项
└── visualization.py      # 可视化工具
```

## Dependencies

- filterpy==1.4.5
- numba==0.43.1
- scikit-learn==0.19.2
- matplotlib==2.2.3
- pillow==6.2.2
- opencv-python==3.4.3.18
- glob2==0.6

安装依赖：
```bash
pip install -r requirements.txt
```

## Usage

### 运行跟踪器

```bash
# 在KITTI验证集上运行
python main.py 


```

### 可视化结果

```bash
python visualization.py 
```

## Algorithm Details

### DOTO Data Association

DOTO数据关联算法通过融合三种距离度量来实现鲁棒的目标匹配：

1. **BEV-IOU**: 计算3D边界框在鸟瞰图上的交并比，反映空间重叠程度
2. **Euclidean Distance**: 计算检测框和跟踪框中心点(x,y,z)之间的直线距离
3. **Mahalanobis Distance**: 基于卡尔曼滤波的预测分布计算距离

这些度量通过加权融合后，使用匈牙利算法找到最优匹配。

### NSA Kalman Filter

NSA卡尔曼滤波器通过以下方式改进状态估计：
- 使用11维状态向量：[x,y,z,θ,l,w,h,vx,vy,vz,ω]
- 根据检测置信度动态调整测量噪声矩阵R
- 实现角度校正确保θ在合理范围内

## Acknowledgement

部分代码借鉴自：
- [SORT](https://github.com/abewley/sort)
- [StrongSORT](https://github.com/dyhBUPT/StrongSORT)

## Future Plans

- nuScenes dataset support coming soon
- More advanced tracking features development

## License
