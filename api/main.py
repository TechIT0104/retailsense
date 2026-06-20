"""RetailSense cloud API.

Run (dev):  uvicorn api.main:app --reload
Bootstrap:  python -m api.seed   (creates admin/owner/worker users + demo data)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.db import Base, engine
from api.routers import alerts, analytics, customers, query, workers
from api.services.consumer import start_mqtt_consumer

logging.basicConfig(level=logging.INFO)

try:
    from prometheus_client import make_asgi_app
    _metrics_app = make_asgi_app()
except ImportError:
    _metrics_app = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    start_mqtt_consumer()
    yield


app = FastAPI(title="RetailSense API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

app.include_router(analytics.router)
app.include_router(customers.router)
app.include_router(alerts.router)
app.include_router(query.router)
app.include_router(workers.router)

if _metrics_app is not None:
    app.mount("/metrics", _metrics_app)


@app.get("/health")
def health():
    return {"status": "ok"}
