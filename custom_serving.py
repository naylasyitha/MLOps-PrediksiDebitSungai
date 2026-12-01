import time
import numpy as np

from fastapi import Request
from fastapi.responses import Response
from prometheus_client import (
    Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
)

from mlflow.pyfunc import load_model
from mlflow.pyfunc.scoring_server import init


# Load Champion model
model = load_model("/opt/ml/model")

# Prediction distribution metric
PREDICTION_VALUE = Histogram(
    "mlflow_prediction_value",
    "Distribution of model prediction values",
    buckets=(0, 10, 20, 30, 40, 50, 75, 100, 150, 200, float("inf"))
)

# Monitor model predictions
original_predict = model.predict

def monitored_predict(*args, **kwargs):
    predictions = original_predict(*args, **kwargs)

    for value in np.asarray(predictions).ravel():
        PREDICTION_VALUE.observe(float(value))

    return predictions

model.predict = monitored_predict

# Initialize MLflow scoring server
app = init(model)

REQUEST_COUNT = Counter(
    "mlflow_http_requests_total",
    "Total number of HTTP requests",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "mlflow_http_request_duration_seconds",
    "HTTP request processing duration in seconds",
    ["method", "endpoint"]
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    status = "500"

    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response

    finally:
        duration = time.perf_counter() - start_time

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=status
        ).inc()

        REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=request.url.path
        ).observe(duration)


@app.get("/metrics")
async def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
