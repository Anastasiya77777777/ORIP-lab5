import time
from contextlib import asynccontextmanager
from typing import List
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST, Counter, Histogram


# ============ 1. Контракты данных (Pydantic) ============

class PredictRequestData(BaseModel):
    f0: float = Field(..., description="Признак f0", example=0.5)
    f1: float = Field(..., description="Признак f1", example=-1.2)
    f2: float = Field(..., description="Признак f2", example=0.3)
    f3: float = Field(..., description="Признак f3", example=1.1)
    f4: float = Field(..., description="Признак f4", example=-0.4)
    f5: float = Field(..., description="Признак f5", example=0.8)
    f6: float = Field(..., description="Признак f6", example=-0.9)
    f7: float = Field(..., description="Признак f7", example=0.2)
    f8: float = Field(..., description="Признак f8", example=1.5)
    f9: float = Field(..., description="Признак f9", example=-0.1)


class PredictResponseData(BaseModel):
    predicted_class: int = Field(..., description="Индекс предсказанного класса (0 или 1)")
    probabilities: List[float] = Field(..., description="Вектор вероятностей распределения по классам")
    model_status: str = Field(..., description="Системный статус и идентификатор версии инференса")


# ============ 2. Singleton: загрузка модели один раз ============

onnx_session = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session
    print("Инициализация сессии: загрузка графа ONNX в оперативную память...")
    onnx_session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
    yield
    print("Остановка сервера: освобождение ресурсов памяти...")
    del onnx_session


app = FastAPI(
    title="ML Classifier API",
    description="Микросервис инференса модели на ONNX Runtime",
    version="1.0.0",
    lifespan=lifespan,
)


# ============ 3. Метрики Prometheus ============

PREDICTIONS_COUNTER = Counter(
    "predictions_total",
    "Суммарное количество обработанных запросов на инференс",
    labelnames=["predicted_class", "model_version"],
)

INFERENCE_LATENCY = Histogram(
    "inference_duration_seconds",
    "Время выполнения полного цикла инференса модели в секундах",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")],
)


# ============ 4. Эндпоинт инференса (синхронный def!) ============

@app.post("/predict", response_model=PredictResponseData)
def predict(data: PredictRequestData):
    if onnx_session is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")

    start_time = time.time()

    input_vector = np.array([[
        data.f0, data.f1, data.f2, data.f3, data.f4,
        data.f5, data.f6, data.f7, data.f8, data.f9,
    ]], dtype=np.float32)

    input_name = onnx_session.get_inputs()[0].name
    outputs = onnx_session.run(None, {input_name: input_vector})

    pred_class = int(outputs[0][0])

    probs = [0.0, 0.0]
    if len(outputs) > 1 and isinstance(outputs[1], list) and len(outputs[1]) > 0:
        prob_dict = outputs[1][0]
        for cls_key, prob in prob_dict.items():
            key = int(cls_key)
            if 0 <= key < 2:
                probs[key] = float(prob)

    # Метрики
    current_version = "lab1_onnx_v1.0"
    PREDICTIONS_COUNTER.labels(
        predicted_class=str(pred_class),
        model_version=current_version,
    ).inc()

    duration = time.time() - start_time
    INFERENCE_LATENCY.observe(duration)

    return PredictResponseData(
        predicted_class=pred_class,
        probabilities=probs,
        model_status=current_version,
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": onnx_session is not None}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)