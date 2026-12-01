from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.model_info import router as model_info_router
from backend.app.api.results import router as results_router

from backend.app.core.config import (
    API_PREFIX,
    PROJECT_NAME,
    VERSION,
)

app = FastAPI(
    title=PROJECT_NAME,
    description="Backend API for EEG-based motor imagery classification.",
    version=VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(
    model_info_router,
    prefix=API_PREFIX
)

app.include_router(
    results_router,
    prefix=API_PREFIX
)


@app.get("/")
def root():
    return {
        "message": "NeuroDecode BCI Backend is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": PROJECT_NAME
    }
    