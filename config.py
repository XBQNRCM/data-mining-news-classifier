"""
Configuration file for TinyBERT Topic Classification
"""

# Data paths
# Using augmented data (CSV format is faster to load)
DATA_FILE = "data/training_news-topic_augmented.csv"  # Augmented dataset with 23,457 samples
OUTPUT_DIR = "outputs"

# Model configuration
MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"
MAX_LENGTH = 128  # Maximum sequence length for tokenization

# Training configuration
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
LEARNING_RATE = 2e-5
NUM_EPOCHS = 5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
SEED = 42

# Data split
TRAIN_RATIO = 0.9
VAL_RATIO = 0.1

# Topic labels (18 categories)
TOPIC_LABELS = [
    '上市保荐书',           # 1
    '保荐/核查意见',        # 2
    '公司章程',             # 3
    '公司章程修订',         # 4
    '关联交易',             # 5
    '分配方案决议公告',     # 6
    '分配方案实施',         # 7
    '分配预案',             # 8
    '半年度报告全文',       # 9
    '发行保荐书',           # 10
    '年度报告全文',         # 11
    '年度报告摘要',         # 12
    '独立董事候选人声明',   # 13
    '独立董事提名人声明',   # 14
    '独立董事述职报告',     # 15
    '股东大会决议公告',     # 16
    '诉讼仲裁',             # 17
    '高管人员任职变动',     # 18
]

# Label to index mapping
LABEL2ID = {label: idx for idx, label in enumerate(TOPIC_LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(TOPIC_LABELS)}

NUM_LABELS = len(TOPIC_LABELS)

