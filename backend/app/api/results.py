from fastapi import APIRouter

from backend.app.services.results_service import (
    load_validation_metrics,
    load_confusion_matrix,
)

from backend.app.schemas.results import ResultsResponse

router = APIRouter()


@router.get("/results", response_model=ResultsResponse)
def get_model_results():

    metrics = load_validation_metrics()
    confusion_matrix = load_confusion_matrix()

    return {
        "metrics": metrics,
        "confusion_matrix": confusion_matrix,
    }