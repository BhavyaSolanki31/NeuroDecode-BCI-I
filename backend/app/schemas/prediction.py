from typing import Union, List
from pydantic import BaseModel


class PredictionRequest(BaseModel):
    eeg_data: Union[
        List[List[float]],
        List[List[List[float]]]
    ]


class SinglePrediction(BaseModel):
    predicted_index: int
    predicted_class: str
    confidence: float
    probabilities: List[float]


class PredictionResponse(BaseModel):
    predictions: List[SinglePrediction]
    total_trials: int