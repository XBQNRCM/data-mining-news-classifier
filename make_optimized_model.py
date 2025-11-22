"""
Script to create optimized model for deployment
Creates a smaller model file by removing training-related components
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch

import config
from model import TinyBERTClassifier


def save_optimized_model():
    """
    Save an optimized version of the model for deployment
    Removes unnecessary components to reduce size
    """
    print("Creating optimized model for deployment...")
    
    # Load model
    model_path = os.path.join(config.OUTPUT_DIR, 'best_model.pt')
    device = torch.device('cpu')
    
    model = TinyBERTClassifier()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Save only the model state dict (smaller file)
    optimized_path = os.path.join(config.OUTPUT_DIR, 'optimized_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'num_labels': config.NUM_LABELS,
            'max_length': config.MAX_LENGTH,
            'label2id': config.LABEL2ID,
            'id2label': config.ID2LABEL,
        }
    }, optimized_path)
    
    print(f"Optimized model saved to {optimized_path}")
    
    # Check file sizes
    original_size = os.path.getsize(model_path) / (1024**2)
    optimized_size = os.path.getsize(optimized_path) / (1024**2)
    
    print(f"Original model size: {original_size:.2f} MB")
    print(f"Optimized model size: {optimized_size:.2f} MB")
    print(f"Size reduction: {(1 - optimized_size/original_size)*100:.2f}%")


if __name__ == "__main__":
    save_optimized_model()
