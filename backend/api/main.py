from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import backtesting_router, predictions_router
from api.settings import settings
from core.exceptions.domain_exceptions import DomainException

app = FastAPI(
    title="Quant Research Platform API",
    description=(
        "Plataforma de investigación y análisis cuantitativo para mercados "
        "financieros, con fines educativos y de investigación. No predice el "
        "mercado con certeza ni promete ganancias: estima distribuciones de "
        "probabilidad sobre escenarios futuros a partir de datos históricos."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DomainException)
async def domain_exception_handler(request: Request, exc: DomainException) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"error": exc.__class__.__name__, "detail": str(exc)},
    )


@app.get("/health", tags=["system"])
async def health_check() -> dict:
    return {"status": "ok"}


app.include_router(predictions_router.router)
app.include_router(backtesting_router.router)


try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except ImportError:
    pass
