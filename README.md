# MBGEP
# MBGEP：基于基因型-环境互作的深度学习表型预测框架

基于深度学习的 Genotype × Environment（G×E）联合建模框架，用于作物复杂性状预测、跨材料泛化评估和跨环境泛化评估。

---

# 目录

* 环境要求
* 数据格式规范
* 文件说明
* 数据划分策略
* 使用流程
* 输出文件
* 模型结构
* 评价指标
* 注意事项

---

# 环境要求

## 依赖包

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn tqdm

pip install torch torchvision torchaudio

# 可选
pip install torch-ema
```

---

## 硬件建议

### CPU

* 推荐 8 核及以上

### GPU

推荐：

* RTX3060
* RTX4060
* RTX4070
* RTX4080

支持 CUDA 加速训练。

### 内存

推荐：

```text
≥16 GB
```

### 存储

建议：

```text
≥10 GB
```

用于模型保存和训练日志。

---

# 数据格式规范

## 1. SNP数据

文件：

```text
Data/snp_dure.npy
```

格式：

```python
(n_materials, snp_channels, n_snps)
```

示例：

```python
(500, 4, 5409)
```

含义：

| 维度           | 说明       |
| ------------ | -------- |
| n_materials  | 材料数量     |
| snp_channels | SNP编码通道数 |
| n_snps       | SNP位点数量  |

---

## 2. 表型数据

文件：

```text
Data/pheno.csv
```

格式：

```csv
Material,Environment,Yield
M001,E01,5.32
M001,E02,4.89
M002,E01,6.12
```

要求：

* 第1列：材料ID
* 第2列：环境ID
* 第3列及以后：待预测表型

---

## 3. 环境数据

文件：

```text
Data/env.csv
```

格式：

```csv
Environment,Date,TMAX,TMIN,Rain
E01,1,30.1,18.2,2.1
E01,2,31.4,19.1,0
E01,3,28.9,17.5,5.6
```

要求：

* 第1列：环境编号
* 第2列：时间索引
* 第3列开始：环境特征

支持：

* 温度
* 降雨量
* 湿度
* 光照
* 土壤参数
* 其他时序环境变量

---

# 文件说明

## config.py

功能：

模型与训练参数配置。

主要参数：

```python
epochs = 164

lr = 1e-3
weight_decay = 1e-3

vector_dim = 16
fusion_dim = 16

group_sizes = [100, 500, 1000]

embed_dim = 16

dropout_rate = 0.45
```

功能：

* 模型结构配置
* 学习率配置
* 训练轮数配置
* Early Stopping配置

---

## predata.py

功能：

数据加载与预处理。

主要内容：

### SNP加载

```python
snp_dure.npy
```

### 表型标准化

```python
StandardScaler
```

### 环境标准化

自动处理：

* NaN
* Inf
* 零方差列

### 数据集划分

支持：

* 随机划分
* 材料独占划分
* 环境独占划分

---

## model2.py

功能：

MBGEP模型主体。

---

### SNP编码器

结构：

```text
SNP
 │
 ▼
Multi-Branch CNN
 │
 ▼
Input Processing Block
 │
 ▼
Branch Fusion
 │
 ▼
SNP Vector
```

特点：

* 多尺度卷积
* 相对位置偏置
* 分支融合

---

### 环境编码器

结构：

```text
Environment
 │
 ▼
CNN
 │
 ▼
CNN
 │
 ▼
GLU
 │
 ▼
Global Pooling
 │
 ▼
Environment Vector
```

特点：

* 时序特征提取
* 门控机制
* 环境压缩表示

---

### Cross Modal Fusion

结构：

```text
SNP Vector
      │
      ▼
Cross Modal Fusion
      ▲
      │
Environment Vector
```

用于：

* 基因型与环境联合建模

---

### Prediction Head

结构：

```text
Fusion Feature
       │
       ▼
Linear
       ▼
Linear
       ▼
Output
```

输出：

```text
Phenotype Prediction
```

---

## fit.py

功能：

单轮训练与验证。

主要功能：

* Forward
* Backward
* AMP混合精度
* EMA更新
* 梯度裁剪
* Pearson计算
* MAE计算

---

## train.py

功能：

训练主入口。

主要流程：

```text
读取数据
    │
    ▼
构建模型
    │
    ▼
训练
    │
    ▼
验证
    │
    ▼
保存最佳模型
    │
    ▼
测试集评估
```

支持：

* EMA
* AMP
* EarlyStopping
* OneCycleLR
* 自动重试训练

---

# 数据划分策略

通过：

```python
predata_type
```

指定。

---

## predata1

随机划分

```text
Train 80%
Valid 10%
Test 10%
```

适用于：

* 常规预测任务

---

## predata2

材料独占划分

```text
Train Materials
Valid Materials
Test Materials
```

特点：

测试材料训练阶段从未出现。

适用于：

* 新品种预测
* 材料泛化评估

---

## predata3

环境独占划分

```text
Train Environments
Valid Environments
Test Environments
```

特点：

测试环境训练阶段完全未知。

适用于：

* 跨环境预测
* 环境泛化评估

---

## predata4

增强随机划分

适用于：

* 综合性能评估
* 大规模训练

---

# 使用流程

## 第一步：准备数据

目录结构：

```text
Project/

├── train.py
├── fit.py
├── model2.py
├── config.py
├── predata.py
├── utils.py

├── Data/
│   ├── snp_dure.npy
│   ├── pheno.csv
│   └── env.csv
```

---

## 第二步：启动训练

示例：

```python
from train import my_train_optimized

my_train_optimized(
    file_load="Yield",
    y_name="Yield",
    myseed=1,
    predata="predata3"
)
```

---

## 第三步：等待训练完成

程序将自动：

```text
训练
 ↓
验证
 ↓
保存最佳模型
 ↓
测试评估
 ↓
输出日志
```

---

# 输出文件

训练完成后：

```text
Output/

└── Yield_20250101_120000_seed1/
    ├── train.log
    ├── best_model.pth.tar
    └── ema_model.pth.tar
```

---

## train.log

包含：

* 参数配置
* 数据统计
* 每轮训练结果
* 验证结果
* 测试结果

---

## best_model.pth.tar

验证集表现最优模型。

---

## ema_model.pth.tar

EMA平滑后的模型。

---

# 评价指标

## Pearson Correlation

```text
Pearson ↑
```

越大越好。

反映预测值与真实值相关程度。

---

## MAE

```text
Mean Absolute Error
```

越小越好。

反映预测误差大小。

---

## 环境内Pearson

策略2中额外计算：

```text
Environment 1 Pearson
Environment 2 Pearson
...
```

最终取平均值。

用于评价跨材料预测能力。

---

# 模型结构

整体框架：

```text
             SNP Data
                 │
                 ▼
        Multi-Branch CNN
                 │
                 ▼
         SNP Feature Vector
                 │
                 ▼
         Cross Modal Fusion
                 ▲
                 │
      Environment Encoder
                 ▲
                 │
         Environment Data
                 │
                 ▼
          Prediction Head
                 │
                 ▼
      Phenotype Prediction
```

---

# 注意事项

## 数据质量检查

训练前建议检查：

* SNP数据无异常值
* 表型无缺失值
* 环境数据完整
* 环境编号一致
* 材料编号一致

---

## 显存不足

可尝试降低：

```python
train_batch
valid_batch

vector_dim
fusion_dim
```

---

## 可重复实验

固定随机种子：

```python
myseed = 1
```

即可复现实验结果。

---

## 混合精度训练

默认支持：

```text
AMP
```

优点：

* 提高训练速度
* 降低显存占用

---

## 早停机制

默认：

```python
patience = 20
```

连续20个Epoch无提升自动停止训练。

---

# 引用

如果本框架用于科研研究，请引用相关项目及论文。
