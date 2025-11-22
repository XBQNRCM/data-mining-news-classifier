"""
Evaluation script for TinyBERT Topic Classification
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer

import config
from model import TinyBERTClassifier
from data_loader import load_data, prepare_data, create_data_loaders


def plot_confusion_matrix(cm, labels, save_path):
    """Plot confusion matrix"""
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def evaluate_model(model_path=None):
    """Evaluate the trained model"""
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Default to best model if not specified
    if model_path is None:
        model_path = os.path.join(config.OUTPUT_DIR, 'best_model.pt')
    
    print(f"\nLoading model from {model_path}...")
    
    # Load data
    print("\nLoading and preparing data...")
    df = load_data(config.DATA_FILE)
    train_texts, val_texts, train_labels, val_labels = prepare_data(
        df, test_size=config.VAL_RATIO, random_state=config.SEED
    )
    
    # Initialize tokenizer
    tokenizer_path = os.path.join(config.OUTPUT_DIR, 'tokenizer')
    if os.path.exists(tokenizer_path):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    # Create data loaders
    _, val_loader = create_data_loaders(
        train_texts, val_texts, train_labels, val_labels,
        tokenizer, config.BATCH_SIZE, config.EVAL_BATCH_SIZE, config.MAX_LENGTH
    )
    
    # Initialize model
    model = TinyBERTClassifier()
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded. Best validation accuracy: {checkpoint['val_acc']:.4f}")
    
    # Evaluate
    print("\nEvaluating model...")
    all_predictions = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            # Get predictions
            predictions, probabilities = model.predict(input_ids, attention_mask)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probabilities.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate accuracy
    accuracy = np.mean(all_predictions == all_labels)
    print(f"\nOverall Accuracy: {accuracy:.4f}")
    
    # Classification report
    print("\n" + "="*50)
    print("Classification Report")
    print("="*50)
    report = classification_report(
        all_labels, all_predictions,
        target_names=config.TOPIC_LABELS,
        digits=4
    )
    print(report)
    
    # Save classification report
    report_path = os.path.join(config.OUTPUT_DIR, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\nClassification report saved to {report_path}")
    
    # Confusion matrix
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(all_labels, all_predictions)
    cm_path = os.path.join(config.OUTPUT_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(cm, config.TOPIC_LABELS, cm_path)
    
    # Per-class accuracy
    print("\n" + "="*50)
    print("Per-class Accuracy")
    print("="*50)
    for i, label in enumerate(config.TOPIC_LABELS):
        mask = all_labels == i
        if mask.sum() > 0:
            class_acc = (all_predictions[mask] == all_labels[mask]).mean()
            print(f"{label}: {class_acc:.4f} ({mask.sum()} samples)")
    
    # Confidence analysis
    print("\n" + "="*50)
    print("Confidence Analysis")
    print("="*50)
    max_probs = np.max(all_probs, axis=1)
    print(f"Mean confidence: {np.mean(max_probs):.4f}")
    print(f"Median confidence: {np.median(max_probs):.4f}")
    print(f"Min confidence: {np.min(max_probs):.4f}")
    print(f"Max confidence: {np.max(max_probs):.4f}")
    
    # Correct vs incorrect predictions confidence
    correct_mask = all_predictions == all_labels
    correct_conf = max_probs[correct_mask]
    incorrect_conf = max_probs[~correct_mask]
    
    print(f"\nCorrect predictions - Mean confidence: {np.mean(correct_conf):.4f}")
    print(f"Incorrect predictions - Mean confidence: {np.mean(incorrect_conf):.4f}")
    
    # Examples of misclassifications
    print("\n" + "="*50)
    print("Sample Misclassifications (first 10)")
    print("="*50)
    misclassified_indices = np.where(all_predictions != all_labels)[0][:10]
    
    for idx in misclassified_indices:
        # Get the actual text index
        actual_idx = idx  # This maps to validation set
        if actual_idx < len(val_texts):
            text = val_texts[actual_idx]
            true_label = config.ID2LABEL[all_labels[idx]]
            pred_label = config.ID2LABEL[all_predictions[idx]]
            confidence = max_probs[idx]
            
            print(f"\nText: {text[:100]}...")
            print(f"True: {true_label} | Predicted: {pred_label} | Confidence: {confidence:.4f}")
    
    print("\n" + "="*50)
    print("Evaluation completed!")
    print("="*50)


if __name__ == "__main__":
    evaluate_model()

