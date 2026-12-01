from fastapi import APIRouter

from backend.app.core.config import (
    PROJECT_NAME,
    EEG_CHANNELS,
    EEG_SAMPLES,
    NUM_CLASSES,
    CLASS_NAMES,
)
from backend.app.schemas.results import ModelInfoResponse

router = APIRouter()


@router.get("/info", response_model=ModelInfoResponse)
def get_model_info():
    return ModelInfoResponse(
        project_name=PROJECT_NAME,
        model_name="ShallowConvNet V2B",
        input_shape=[EEG_CHANNELS, EEG_SAMPLES],
        class_names=CLASS_NAMES,
        num_classes=NUM_CLASSES,
    )