"""
Data loading and preprocessing for TinyBERT Topic Classification
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
import config


class NewsDataset(Dataset):
    """Dataset for news topic classification"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize the text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def load_data(data_file):
    """
    Load data from Excel or CSV file
    
    Args:
        data_file: Path to the Excel or CSV file
        
    Returns:
        DataFrame with doc_id, news_title, and topic columns
    """
    print(f"Loading data from {data_file}...")
    
    # Auto-detect file format and load accordingly
    if data_file.endswith('.csv'):
        df = pd.read_csv(data_file, encoding='utf-8-sig')
    elif data_file.endswith('.xlsx') or data_file.endswith('.xls'):
        df = pd.read_excel(data_file)
    else:
        raise ValueError(f"Unsupported file format: {data_file}. Please use .csv or .xlsx")
    
    # Display basic information
    print(f"Total samples: {len(df)}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Check for missing values
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    # Display topic distribution
    print(f"\nTopic distribution:")
    print(df['topic'].value_counts().sort_index())
    
    return df


def prepare_data(df, test_size=0.1, random_state=42):
    """
    Prepare train and validation datasets
    
    Args:
        df: DataFrame with news data
        test_size: Fraction of data to use for validation
        random_state: Random seed for reproducibility
        
    Returns:
        train_texts, val_texts, train_labels, val_labels
    """
    # Extract texts and labels
    texts = df['news_title'].tolist()
    
    # Convert topic labels to integer indices
    labels = [config.LABEL2ID[topic] for topic in df['topic']]
    
    # Split into train and validation sets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels  # Maintain class distribution
    )
    
    print(f"\nTrain samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    
    return train_texts, val_texts, train_labels, val_labels


def create_data_loaders(train_texts, val_texts, train_labels, val_labels, 
                       tokenizer, batch_size=32, eval_batch_size=64, max_length=128):
    """
    Create DataLoader objects for training and validation
    
    Args:
        train_texts: List of training texts
        val_texts: List of validation texts
        train_labels: List of training labels
        val_labels: List of validation labels
        tokenizer: Tokenizer object
        batch_size: Batch size for training
        eval_batch_size: Batch size for evaluation
        max_length: Maximum sequence length
        
    Returns:
        train_loader, val_loader
    """
    # Create datasets
    train_dataset = NewsDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = NewsDataset(val_texts, val_labels, tokenizer, max_length)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test data loading
    df = load_data(config.DATA_FILE)
    train_texts, val_texts, train_labels, val_labels = prepare_data(df)
    
    # Test tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    train_loader, val_loader = create_data_loaders(
        train_texts, val_texts, train_labels, val_labels,
        tokenizer, config.BATCH_SIZE, config.EVAL_BATCH_SIZE, config.MAX_LENGTH
    )
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Test a batch
    batch = next(iter(train_loader))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Attention mask shape: {batch['attention_mask'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")

