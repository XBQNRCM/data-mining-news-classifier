# TinyBERT 金融新闻主题分类

基于 TinyBERT 的金融新闻文本分类项目，用于将新闻标题分类到 18 个预定义的主题类别。

### 模型信息

- **基础模型**: huawei-noah/TinyBERT_General_4L_312D
- **模型参数量**: 14,355,882 (约 14.5M)
- **模型大小**: 54.77 MB (优化后)

## 📁 项目结构

```
project/
├── data/
│   ├── training_news-topic.xlsx              # 原始训练数据 (20,000 条)
│   ├── training_news-topic_augmented.xlsx   # 增强后的训练数据 (23,457 条)
│   └── training_news-topic_augmented.csv    # 增强后的训练数据 CSV 格式
├── outputs/                         # 训练输出目录
│   ├── best_model.pt               # 最佳模型 (验证准确率最高)
│   ├── optimized_model.pt          # 优化版模型 (用于生产部署)
│   ├── final_model.pt              # 最终模型
│   ├── tokenizer/                  # 分词器
│   ├── training_history.json       # 训练历史
│   ├── classification_report.txt   # 分类报告
│   └── confusion_matrix.png        # 混淆矩阵
├── config.py                       # 配置文件
├── data_loader.py                  # 数据加载和预处理
├── model.py                        # TinyBERT 模型定义
├── train.py                        # 训练脚本
├── evaluate.py                     # 评估脚本
├── deploy.py                       # CPU 部署类 (NewsClassifierCPU)
├── api.py                          # FastAPI REST API
├── make_optimized_model.py         # 生成优化模型脚本
├── data_augmentation.ipynb         # 数据增强 notebook
├── requirements.txt                # 依赖包
└── README.md                       # 项目文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
python train.py
```

**训练配置**：
- 模型: TinyBERT_General_4L_312D
- 批次大小: 32 (训练) / 64 (验证)
- 学习率: 2e-5
- 训练轮数: 5
- 最大序列长度: 128
- 优化器: AdamW with warmup
- 训练设备: NVIDIA RTX 5090
- 训练时间: 约 2 分钟

**数据集**：
- 使用增强后的数据集 (23,457 条)
  - 原始数据: 20,000 条
  - Identity Mapping: 360 条 (每个 label 20 条)
  - 企业名与标题随机组合: 2,150 条
  - 过采样: 947 条
- 训练集: 约 21,111 (90%)
- 验证集: 约 2,346 (10%)
- 标签不平衡比例: 从 17.4:1 降低到 7.8:1

### 3. 数据增强 (可选)

项目已包含增强后的数据集。如果需要重新生成或调整增强策略，可以运行：

```bash
jupyter notebook data_augmentation.ipynb
```

**数据增强策略**：
1. **Identity Mapping**: 每个 label 添加 20 条恒等映射样本（共 360 条）
2. **企业名与标题随机组合**: 从原数据提取企业名和标题，随机重组（约 2,150 条）
3. **过采样**: 对少数类进行过采样，平衡数据分布（约 947 条）

### 4. 评估模型

```bash
python evaluate.py
```

评估脚本会生成：
- 分类报告 (precision, recall, F1-score)
- 混淆矩阵可视化
- 每个类别的准确率
- 置信度分析
- 错误分类样本

### 5. 生成优化模型（生产部署前）

```bash
python make_optimized_model.py
```

**优化效果**：
- 优化前: 163.63 MB (包含 optimizer state)
- 优化后: 54.79 MB (仅模型权重)
- 压缩比: 66.51%

### 6. 测试 CPU 部署

```bash
python deploy.py
```

测试功能：
- 单条预测测试
- 批量预测测试
- 推理速度测试
- 模型大小验证

### 7. 启动 REST API

```bash
python api.py
# 或
uvicorn api:app --host 0.0.0.0 --port 8000
```

**API 端点**：
- `POST /predict_topic`: 预测新闻主题
  - 输入: `{"news_text": "新闻标题"}`
  - 输出: `{"topic": "12", "probability": "0.63"}`
- `GET /health`: 健康检查
- `GET /`: API 信息

**测试 API**：
```bash
curl -X POST "http://localhost:8000/predict_topic" \
     -H "Content-Type: application/json" \
     -d '{"news_text": "金陵药业:中信证券股份有限公司关于..."}'
```

## 📊 模型性能

### 总体性能

- **验证集准确率**: 95.05%
- **Macro Avg F1-Score**: 0.9263
- **Weighted Avg F1-Score**: 0.9480

### 各类别性能 (Top 10)

| 类别 | Precision | Recall | F1-Score | Support |
|------|-----------|---------|----------|---------|
| 上市保荐书 | 1.0000 | 1.0000 | 1.0000 | 37 |
| 发行保荐书 | 1.0000 | 1.0000 | 1.0000 | 34 |
| 年度报告全文 | 0.9897 | 1.0000 | 0.9948 | 96 |
| 年度报告摘要 | 1.0000 | 1.0000 | 1.0000 | 85 |
| 半年度报告全文 | 1.0000 | 0.9888 | 0.9944 | 89 |
| 独立董事候选人声明 | 1.0000 | 1.0000 | 1.0000 | 68 |
| 独立董事提名人声明 | 1.0000 | 1.0000 | 1.0000 | 58 |
| 独立董事述职报告 | 1.0000 | 1.0000 | 1.0000 | 173 |
| 保荐/核查意见 | 0.9915 | 0.9966 | 0.9940 | 586 |
| 股东大会决议公告 | 0.9412 | 1.0000 | 0.9697 | 48 |

### 较低性能类别

- **诉讼仲裁**: F1-Score 0.5000 (样本数: 43)
  - 原因：样本数较少，且特征可能与其他类别重叠
- **分配预案**: F1-Score 0.7564 (样本数: 91)
  - 原因：与"分配方案实施"、"分配方案决议公告"等类别较为相似

### CPU 部署性能

- **单条推理**: 4-11 ms/sample（首次较慢，后续更快）
- **批量推理**: 约 3 ms/sample (batch_size=64)
- **内存占用**: < 400 MB ✅

## 💡 代码示例

### 方法一：使用 NewsClassifierCPU（推荐）

```python
from deploy import NewsClassifierCPU

# 初始化（自动使用 optimized_model.pt）
classifier = NewsClassifierCPU()

# 单条预测
topic, confidence, prob_dict = classifier.predict_single("新闻标题")

print(f"预测主题: {topic}")
print(f"置信度: {confidence:.4f}")
print(f"所有类别概率: {prob_dict}")

# 批量预测
texts = ["新闻1", "新闻2", "新闻3"]
results = classifier.predict_batch(texts)

for text, topic, conf in results:
    print(f"{text[:50]}... -> {topic} (置信度: {conf:.4f})")
```

### 方法二：使用 FastAPI

```python
from api import app
import uvicorn

# 启动 API 服务
uvicorn.run(app, host="0.0.0.0", port=8000)
```

## 🎓 18 个主题类别

1. 上市保荐书
2. 保荐/核查意见
3. 公司章程
4. 公司章程修订
5. 关联交易
6. 分配方案决议公告
7. 分配方案实施
8. 分配预案
9. 半年度报告全文
10. 发行保荐书
11. 年度报告全文
12. 年度报告摘要
13. 独立董事候选人声明
14. 独立董事提名人声明
15. 独立董事述职报告
16. 股东大会决议公告
17. 诉讼仲裁
18. 高管人员任职变动

## ⚙️ 配置说明

主要配置在 `config.py` 中：

```python
# 模型配置
MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"
MAX_LENGTH = 128
NUM_LABELS = 18

# 训练配置
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# 数据划分
TRAIN_RATIO = 0.9
VAL_RATIO = 0.1
```

## 🔧 环境要求

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- GPU (用于训练，推荐 RTX 4090)
- CPU (用于部署，内存占用 < 400MB)

## 📝 技术特点

### 模型优势

1. **轻量化**: TinyBERT 仅有 14.5M 参数，适合资源受限环境
2. **高准确率**: 验证集达到 95.05% 准确率
3. **快速推理**: CPU 上单条推理仅需 4-11 ms
4. **内存友好**: 模型大小 < 55 MB，远低于 400 MB 限制

### 工程优化

1. **数据预处理**: 使用 stratified split 保持类别分布
2. **训练优化**: 
   - 学习率预热 (warmup)
   - 梯度裁剪 (gradient clipping)
   - AdamW 优化器
3. **部署优化**:
   - 优先使用优化模型 (optimized_model.pt)
   - 单例模式减少内存占用
   - 移除训练组件
   - 批量推理加速
   - 完善的错误处理和日志记录

## 🐛 常见问题

### Q: 网络连接失败无法下载模型？
A: 项目已配置 HuggingFace 镜像 (hf-mirror.com)，无需额外配置。

### Q: GPU 内存不足？
A: 减小 `config.py` 中的 `BATCH_SIZE`，例如改为 16 或 8。

### Q: 模型文件在哪里？
A: 训练后的模型保存在 `outputs/` 目录下。

### Q: 如何在 CPU 上运行？
A: 所有推理脚本默认支持 CPU，会自动检测设备。

### Q: 生产环境使用哪个模型？
A: 优先使用 `optimized_model.pt`（更小更快）。如果不存在，会自动回退到 `best_model.pt`。

### Q: 如何生成优化模型？
A: 运行 `python make_optimized_model.py` 即可生成优化模型。

## 📊 性能优化建议

1. **批量推理**: 使用 `predict_batch()` 处理多条新闻更快
2. **模型缓存**: 使用单例模式避免重复加载
3. **序列截断**: 根据实际新闻长度调整 `MAX_LENGTH`
4. **量化**: 可使用 PyTorch 量化进一步压缩模型

## 📚 参考资料

- TinyBERT: https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D
- PyTorch: https://pytorch.org/
- Transformers: https://huggingface.co/docs/transformers/
- FastAPI: https://fastapi.tiangolo.com/

## 🤝 作者

大作业 Subtask 2 - 金融新闻主题分类

## 📄 许可

仅用于学术目的

---

**提示**: 
- 首次运行会下载预训练模型（约 50MB），后续运行会使用缓存
- 生产部署前请运行 `make_optimized_model.py` 生成优化模型
- API 服务会自动使用优化模型（如果存在）
