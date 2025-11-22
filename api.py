"""
FastAPI REST API for TinyBERT News Topic Classification
Provides /predict_topic endpoint for topic classification
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from deploy import NewsClassifierCPU
import config

# Initialize FastAPI app
app = FastAPI(
    title="TinyBERT News Topic Classification API",
    description="API for classifying financial news into 18 predefined topic categories",
    version="1.0.0"
)

# Global classifier instance (singleton)
classifier: Optional[NewsClassifierCPU] = None


def get_classifier():
    """
    Get or initialize the classifier (singleton pattern)
    
    Note: NewsClassifierCPU will automatically use optimized_model.pt 
    if available, otherwise falls back to best_model.pt
    """
    global classifier
    if classifier is None:
        classifier = NewsClassifierCPU()  # Will use optimized_model.pt by default
    return classifier


# Request/Response models
class NewsTextRequest(BaseModel):
    """Request model for topic prediction"""
    news_text: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "news_text": "金陵药业:中信证券股份有限公司关于金陵药业股份有限公司2023年度向特定对象发行A股股票之上市保荐书(修订)"
            }
        }


class TopicResponse(BaseModel):
    """Response model for topic prediction"""
    topic: str  # Topic number as string (1-18)
    probability: str  # Probability as string (e.g., "0.63")
    
    class Config:
        json_schema_extra = {
            "example": {
                "topic": "12",
                "probability": "0.63"
            }
        }


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "TinyBERT News Topic Classification API",
        "version": "1.0.0",
        "endpoints": {
            "/predict_topic": "POST - Predict topic for a news text",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/predict_topic", response_model=TopicResponse)
async def predict_topic(request: NewsTextRequest):
    """
    Predict the topic of a financial news text
    
    Args:
        request: NewsTextRequest containing news_text (string)
        
    Returns:
        TopicResponse with:
            - topic: Topic number as string (1-18)
            - probability: Probability as string (e.g., "0.63")
    """
    # Validate input
    if not request.news_text or not request.news_text.strip():
        raise HTTPException(status_code=400, detail="news_text cannot be empty")
    
    try:
        # Get classifier
        clf = get_classifier()
        
        # Predict
        pred_topic, confidence, _ = clf.predict_single(request.news_text, return_prob=True)
        
        # Convert topic label to number (1-18)
        # Find the index of the predicted topic in TOPIC_LABELS
        topic_index = config.LABEL2ID[pred_topic]
        topic_number = str(topic_index + 1)  # Convert to 1-based (1-18)
        
        # Format probability as string with 2 decimal places
        probability_str = f"{confidence:.2f}"
        
        return TopicResponse(
            topic=topic_number,
            probability=probability_str
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

