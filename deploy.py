"""
CPU Deployment and Inference class for TinyBERT Topic Classification
Optimized for CPU inference with memory constraints (< 400MB)

Production-ready features:
- CPU-only inference
- Memory efficient (no gradient computation)
- Batch processing support
- Error handling
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import numpy as np
from transformers import AutoTokenizer
import logging
import time

import config
from model import TinyBERTClassifier, get_model_size_mb

# Setup logging (can be configured for production)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NewsClassifierCPU:
    """
    Optimized CPU inference class for news topic classification
    """
    
    def __init__(self, model_path=None, tokenizer_path=None):
        """
        Initialize the classifier for CPU inference
        
        Args:
            model_path: Path to the saved model checkpoint
            tokenizer_path: Path to the saved tokenizer
        """
        # Force CPU device
        self.device = torch.device('cpu')
        logger.info(f"Using device: {self.device}")
        
        # Default paths - prefer optimized model for production
        if model_path is None:
            optimized_path = os.path.join(config.OUTPUT_DIR, 'optimized_model.pt')
            best_model_path = os.path.join(config.OUTPUT_DIR, 'best_model.pt')
            
            # Prefer optimized model, fallback to best_model if not available
            if os.path.exists(optimized_path):
                model_path = optimized_path
                logger.info("Using optimized model for production deployment")
            elif os.path.exists(best_model_path):
                model_path = best_model_path
                logger.warning("Optimized model not found, using best_model.pt. Run make_optimized_model.py to create optimized model.")
            else:
                raise FileNotFoundError(f"Neither optimized_model.pt nor best_model.pt found in {config.OUTPUT_DIR}")
        
        if tokenizer_path is None:
            tokenizer_path = os.path.join(config.OUTPUT_DIR, 'tokenizer')
            if not os.path.exists(tokenizer_path):
                tokenizer_path = config.MODEL_NAME
        
        try:
            logger.info(f"Loading tokenizer from {tokenizer_path}...")
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            
            logger.info(f"Loading model from {model_path}...")
            self.model = TinyBERTClassifier()
            
            # Load checkpoint
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle both optimized_model.pt and best_model.pt formats
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                # Fallback: assume the checkpoint is the state dict itself
                self.model.load_state_dict(checkpoint)
            
            # Log model type
            if 'config' in checkpoint:
                logger.info("Loaded optimized model (production-ready)")
            else:
                logger.info("Loaded training checkpoint (contains optimizer state)")
            
            # Move to CPU and set to eval mode
            self.model.to(self.device)
            self.model.eval()
            
            # Disable gradient computation for inference (memory optimization)
            for param in self.model.parameters():
                param.requires_grad = False
            
            # Get model size
            model_size = get_model_size_mb(self.model)
            logger.info(f"Model size: {model_size:.2f} MB")
            
            if model_size > 400:
                logger.warning(f"Model size ({model_size:.2f} MB) exceeds 400 MB limit!")
            else:
                logger.info(f"Model size is within 400 MB limit")
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def predict_single(self, text, return_prob=True):
        """
        Predict the topic of a single news title
        
        Args:
            text: News title text
            return_prob: Whether to return probability scores
            
        Returns:
            If return_prob=True: (predicted_topic, confidence, all_probabilities)
            If return_prob=False: predicted_topic
        """
        # Tokenize input
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=config.MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Get predictions
        with torch.no_grad():
            predictions, probabilities = self.model.predict(input_ids, attention_mask)
        
        # Get predicted class
        pred_idx = predictions.item()
        pred_topic = config.ID2LABEL[pred_idx]
        
        if return_prob:
            # Get confidence and all probabilities
            probs = probabilities[0].cpu().numpy()
            confidence = probs[pred_idx]
            
            # Create probability dict
            prob_dict = {config.ID2LABEL[i]: float(probs[i]) for i in range(len(probs))}
            
            return pred_topic, float(confidence), prob_dict
        else:
            return pred_topic
    
    def predict_batch(self, texts, batch_size=64):
        """
        Predict topics for a batch of news titles
        
        Args:
            texts: List of news title texts
            batch_size: Batch size for processing
            
        Returns:
            List of tuples: (text, predicted_topic, confidence)
        """
        results = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize batch
            encoding = self.tokenizer(
                batch_texts,
                add_special_tokens=True,
                max_length=config.MAX_LENGTH,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Get predictions
            with torch.no_grad():
                predictions, probabilities = self.model.predict(input_ids, attention_mask)
            
            # Process results
            for j, (pred_idx, prob) in enumerate(zip(predictions, probabilities)):
                pred_idx = pred_idx.item()
                pred_topic = config.ID2LABEL[pred_idx]
                confidence = prob[pred_idx].item()
                
                results.append((batch_texts[j], pred_topic, confidence))
        
        return results


if __name__ == "__main__":
    """
    Test script for NewsClassifierCPU
    Tests single and batch prediction functionality
    """
    print("="*70)
    print("NewsClassifierCPU - Production Test")
    print("="*70)
    
    # Test examples
    test_examples = [
        "金陵药业:中信证券股份有限公司关于金陵药业股份有限公司2023年度向特定对象发行A股股票之上市保荐书(修订)",
        "奇德新材:独立董事候选人声明-谢泓",
        "天奥电子:公司章程(2023年6月)",
        "圣阳股份:关于2022年度利润分配预案的公告",
        "金晶科技:金晶科技2023年半年度报告",
    ]
    
    try:
        # Initialize classifier
        print("\n[1/3] Initializing classifier...")
        classifier = NewsClassifierCPU()
        
        # Test single prediction
        print(f"\n[2/3] Testing single prediction...")
        print("-"*70)
        for i, text in enumerate(test_examples[:3], 1):
            print(f"\nTest {i}:")
            print(f"Text: {text[:60]}...")
            
            start_time = time.time()
            pred_topic, confidence, prob_dict = classifier.predict_single(text)
            inference_time = (time.time() - start_time) * 1000
            
            print(f"  Predicted Topic: {pred_topic}")
            print(f"  Confidence: {confidence:.4f}")
            print(f"  Inference Time: {inference_time:.2f} ms")
            
            # Show top 3 predictions
            top_3 = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"  Top 3 predictions:")
            for topic, prob in top_3:
                print(f"    {topic}: {prob:.4f}")
        
        # Test batch prediction
        print(f"\n[3/3] Testing batch prediction...")
        print("-"*70)
        start_time = time.time()
        batch_results = classifier.predict_batch(test_examples)
        batch_time = (time.time() - start_time) * 1000
        
        print(f"\nProcessed {len(test_examples)} texts in {batch_time:.2f} ms")
        print(f"Average time per text: {batch_time/len(test_examples):.2f} ms")
        
        print(f"\nResults:")
        for text, topic, conf in batch_results:
            print(f"  {text[:50]}... -> {topic} (conf: {conf:.4f})")
        
        print("\n" + "="*70)
        print("✓ All tests passed!")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)

