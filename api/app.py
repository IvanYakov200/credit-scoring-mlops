import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.model import load_model, predict_probabilities

from src.schema import FEATURES

from api.schemas import (
    ClientFeatures,
    PredictionResponse,
    BatchPredictionRequest,
    ModelInfoResponse,
)

logger = logging.getLogger("uvicorn.error")

THRESHOLD = 0.5

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Запуск приложения...")

    app.state.session = None
    app.state.model_sha256 = None

    try:
        session, model_sha256 = load_model()

        metadata = session.get_modelmeta().custom_metadata_map

        app.state.session = session
        app.state.model_sha256 = model_sha256

        logger.info("ONNX-модель успешно загружена!")

        logger.info(
            "Название модели: %s",
            metadata["model_name"]
        )

        logger.info(
            "Версия модели: %s",
            metadata["model_version"]
        )

        logger.info(
            "SHA-256: %s",
            model_sha256
        )

        logger.info(
            "Устройство: %s",
            session.get_providers()
        )

    except Exception:
        logger.exception("Ошибка загрузки ONNX-модели")

    try:
        yield

    finally:
        app.state.session = None
        app.state.model_sha256 = None

        logger.info("Приложение остановлено")

app = FastAPI(
    title="Credit Scoring API",
    description="REST API для прогнозирования вероятности дефолта",
    version="0.2.0",
    lifespan=lifespan
)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get(
    "/ready",
    responses={
        503: {"description": "Модель недоступна"}
    }
)
def readiness_check(request: Request):

    if request.app.state.session is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена"
        )

    return {
        "status": "ready",
        "model_loaded": True
    }
    
@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
    summary="Прогнозирование дефолта клиента",
    responses={
        503: {"description": "Модель недоступна"}
    }
)
def predict(
    client: ClientFeatures,
    request: Request
):
    return run_predictions(request, client)[0]

def run_predictions(
    request: Request,
    data: ClientFeatures | BatchPredictionRequest
) -> list[PredictionResponse]:

    session = request.app.state.session

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена"
        )

    model_input = data.to_model_input()

    probabilities = predict_probabilities(
        session,
        model_input
    )

    predictions = [
        PredictionResponse(
            default_probability=probability,
            predicted_class=int(
                probability >= THRESHOLD
            ),
            threshold=THRESHOLD
        )
        for probability in probabilities
    ]

    return predictions

def predict(
    client: ClientFeatures,
    request: Request
    ):
    session = request.app.state.session

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена"
        )

    model_input = client.to_model_input()

    probability = predict_probability(
        session,
        model_input
    )

    predicted_class = int(
        probability >= THRESHOLD
    )

    return PredictionResponse(
        default_probability=probability,
        predicted_class=predicted_class,
        threshold=THRESHOLD
    )
    

@app.post(
    "/predict/batch",
    response_model=list[PredictionResponse],
    tags=["Predictions"],
    summary="Пакетное прогнозирование дефолта",
    responses={
        503: {"description": "Модель недоступна"}
    }
)
def predict_batch(
    batch: BatchPredictionRequest,
    request: Request
):
    return run_predictions(request, batch)

@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["Model"],
    summary="Получение информации о загруженной модели",
    responses={
        503: {"description": "Модель недоступна"}
    }
)
def model_info(request: Request):

    session = request.app.state.session

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена"
        )

    metadata = session.get_modelmeta().custom_metadata_map

    return ModelInfoResponse(
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
        api_version=request.app.version,
        model_format="ONNX",
        model_sha256=request.app.state.model_sha256,
        providers=session.get_providers(),
        feature_count=len(FEATURES),
        features=list(FEATURES),
        threshold=THRESHOLD
    )