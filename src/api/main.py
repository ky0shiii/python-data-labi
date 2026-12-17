from contextlib import asynccontextmanager
import logging
from time import perf_counter
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from src.api import service
from src.api.schemas import Health, Stats, PredictIn, PredictOut, Importance
from src.config import LOGS, ROOT

logger = logging.getLogger("weather")
logger.setLevel(logging.INFO)
logger.addHandler(logging.FileHandler(LOGS / "api.log", encoding="utf-8"))


@asynccontextmanager
async def lifespan(app):
    service.load()
    yield


app = FastAPI(title="События NOAA и солнечная карта", version="1.0",
              description="Класс 1 — GHI ячейки выше опорной медианы 4,395119.",
              lifespan=lifespan, docs_url=None)

# В комплекте на флешке документация открывается без сети.
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles

assets = ROOT / "offline/swagger"
if assets.is_dir():
    app.mount("/swagger", StaticFiles(directory=assets), name="swagger")


@app.get("/docs", include_in_schema=False)
def docs():
    options = {}
    if assets.is_dir():
        options = {"swagger_js_url": "/swagger/swagger-ui-bundle.js",
                   "swagger_css_url": "/swagger/swagger-ui.css",
                   "swagger_favicon_url": "data:,"}
    return get_swagger_ui_html(openapi_url="/openapi.json", title=app.title, **options)


@app.middleware("http")
async def journal(request, call_next):
    t = perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Ошибка сервиса")
        response = JSONResponse({"detail": "Внутренняя ошибка сервиса"}, status_code=500)
    logger.info("%s %s %d %.4f", request.method, request.url.path,
                response.status_code, perf_counter() - t)
    return response


@app.get("/health", response_model=Health, summary="Состояние сервиса")
def health():
    return service.health()


@app.get("/groups/{name}/stats", response_model=Stats, summary="Статистика GHI по виду события")
def group(name: str):
    result = service.group_stats(name)
    if result is None:
        raise HTTPException(404, "Группа не найдена")
    return result


@app.get("/features/top", response_model=list[Importance], summary="Важность признаков")
def top(limit: int = Query(10, ge=1, le=10)):
    return service.top[:limit]


@app.post("/predict", response_model=PredictOut, summary="Класс GHI и вероятности")
def predict(item: PredictIn):
    if not service.ready():
        raise HTTPException(503, "Модель или витрина не загружена. См. раздел «Данные» в README.")
    return service.predict(item)

