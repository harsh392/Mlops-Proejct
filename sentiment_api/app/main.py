from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, status
from contextlib import asynccontextmanager
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import time 


class RequestItem(BaseModel):
    text : str

class ResponseItem(BaseModel):
    text : str
    sentiment : float
    label : str

# Global variable (loaded once when app starts)
tokenizer = None
model = None





@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    global model, tokenizer

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

    yield
    # Clean up the ML models and release the resources


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def root():
    return {"status": "Healthy"}

    
@app.post("/analyze", response_model = ResponseItem)
async def parse_sentiment(json_str: RequestItem):

    if model is None or tokenizer is None: 
        raise HTTPException(
            status_code=503,  # Service Unavailable
            detail="Model not loaded. Try again later."
        )

    if not json_str.text or json_str.text.strip() == '':
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if len(json_str.text) > 1000:
        raise HTTPException(status_code=400, detail="Text too long (max 1000 chars)")


    # Use already-loaded model
    text = json_str.text
    start_time = time.time()
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation = True, padding = True)
        with torch.no_grad():
            logits = model(**inputs).logits

        predicted_class_id = logits.argmax().item()
        label = model.config.id2label[predicted_class_id]
        sentiment = torch.softmax(logits, dim=1)[0][1].item()
        end_time = time.time()

        print(f' for text = {text} we took {end_time - start_time} much time ')
        return {'text': json_str.text, 'sentiment' : sentiment , 'label' : label }

    except ValueError as e:
        # User input issue
        raise HTTPException(status_code=400, detail=f"Invalid input: {str(e)}")

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Process failed due to this error : {str(e)}"
        )
