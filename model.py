"""
TinyBERT model for text classification
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
import config


class TinyBERTClassifier(nn.Module):
    """
    TinyBERT model with a classification head
    """
    
    def __init__(self, model_name=config.MODEL_NAME, num_labels=config.NUM_LABELS, dropout=0.1):
        super(TinyBERTClassifier, self).__init__()
        
        # Load TinyBERT configuration
        self.config = AutoConfig.from_pretrained(model_name)
        
        # Load TinyBERT base model
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Get hidden size from config
        self.hidden_size = self.config.hidden_size
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Classification head
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Ground truth labels (optional)
            
        Returns:
            Dictionary with loss (if labels provided) and logits
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation (first token)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout
        pooled_output = self.dropout(pooled_output)
        
        # Get logits
        logits = self.classifier(pooled_output)
        
        # Calculate loss if labels are provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits
        }
    
    def predict(self, input_ids, attention_mask):
        """
        Make predictions with probabilities
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            
        Returns:
            predictions: Predicted class indices
            probabilities: Class probabilities
        """
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            logits = outputs['logits']
            
            # Get probabilities
            probabilities = torch.softmax(logits, dim=-1)
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            
        return predictions, probabilities


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model):
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb


if __name__ == "__main__":
    # Test model initialization
    print("Initializing TinyBERT model...")
    model = TinyBERTClassifier()
    
    print(f"\nModel architecture:")
    print(model)
    
    print(f"\nNumber of trainable parameters: {count_parameters(model):,}")
    print(f"Model size: {get_model_size_mb(model):.2f} MB")
    
    # Test forward pass
    batch_size = 4
    seq_length = 128
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones((batch_size, seq_length))
    labels = torch.randint(0, config.NUM_LABELS, (batch_size,))
    
    outputs = model(input_ids, attention_mask, labels)
    
    print(f"\nTest forward pass:")
    print(f"Loss: {outputs['loss'].item():.4f}")
    print(f"Logits shape: {outputs['logits'].shape}")
    
    # Test prediction
    predictions, probabilities = model.predict(input_ids, attention_mask)
    print(f"\nPredictions shape: {predictions.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Sample predictions: {predictions}")
    print(f"Sample probabilities: {probabilities[0]}")

