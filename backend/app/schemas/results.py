from typing import List, Dict, Any
from pydantic import BaseModel


class ModelInfoResponse(BaseModel):
    project_name: str
    model_name: str
    input_shape: List[int]
    class_names: List[str]
    num_classes: int


class MetricsResponse(BaseModel):
    accuracy_percent: float
    balanced_accuracy_percent: float
    macro_precision_percent: float
    macro_recall_percent: float
    macro_f1_percent: float


class ConfusionMatrixResponse(BaseModel):
    class_names: List[str]
    matrix: List[List[int]]


class ResultsResponse(BaseModel):
    metrics: Dict[str, Any]
    confusion_matrix: ConfusionMatrixResponse