from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, status

app = FastAPI()

class RequestItem(BaseModel):
    text : str

class ResponseItem(BaseModel):
    text : str
    sentiment : float
    label : str


@app.get("/health")
async def root():
    return {"status": "Healthy"}

@app.post("/analyze", response_model = ResponseItem)
async def parse_sentiment(json_str: RequestItem):


    text_lower = json_str.text

    if (text_lower == ''):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Text cannot be empty")
    
    if(len(text_lower) > 1000):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Text too long")

    sentiment = 0.5
    label = 'neutral'
    if(' good ' in text_lower or ' great '  in text_lower or ' awesome ' in text_lower):
        sentiment = 0.8
        label = 'positive'

    elif(' bad ' in text_lower or ' terrible ' in text_lower or ' awful ' in text_lower):
        sentiment = 0.2
        label = 'negative'
    else:
        sentiment = 0.5
        label = 'neutral'
    

    return {'text': json_str.text, 'sentiment' : sentiment , 'label' : label }