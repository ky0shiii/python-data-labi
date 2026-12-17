from datetime import date as Date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Group = Literal["debris flow", "dust devil", "flash flood", "flood", "funnel cloud",
                "hail", "heavy rain", "lightning", "marine hail", "marine high wind",
                "marine lightning", "marine strong wind", "marine thunderstorm wind",
                "thunderstorm wind", "tornado", "waterspout"]


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    latitude: float = Field(ge=-90, lt=90, examples=[29.4])
    longitude: float = Field(ge=-180, lt=180, examples=[-95.43])
    wind_speed_100m: float = Field(ge=0, le=50, examples=[6.239376])
    date: Date = Field(ge=Date(2021, 1, 1), le=Date(2023, 12, 31), examples=["2021-01-06"])
    event_type: Group = Field(examples=["hail"])
    text: str = Field(min_length=1, max_length=12000, examples=[
        "Severe hail (1 in.) was observed by a member of the public as a squall line moved through Brazoria County."])


class Health(BaseModel):
    status: str
    model_loaded: bool
    rows: int
    model_version: str


class Stats(BaseModel):
    count: int
    median: float
    mean: float
    missing_share: float


class Importance(BaseModel):
    feature: str
    importance: float


class PredictOut(BaseModel):
    prediction: int
    probabilities: dict[str, float]
    model_version: str
