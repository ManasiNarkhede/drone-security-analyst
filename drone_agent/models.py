"""Shared data types."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["vehicle", "person", "animal", "object", "hazard"]
Action = Literal[
    "present", "entering", "leaving", "parked", "moving", "standing", "loitering",
    "climbing", "forcing", "prowling", "lying", "fighting", "unattended",
]
Severity = Literal["low", "medium", "high", "critical"]
SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class Telemetry(BaseModel):
    ts: datetime
    zone: str
    x: float
    y: float
    altitude_m: float
    battery_pct: float


class Frame(BaseModel):
    frame_id: int
    telemetry: Telemetry
    description: str
    image: str | None = None
    detections: "list[Detection] | None" = Field(
        None, description="Set when the image was read in advance")


class Detection(BaseModel):
    """One object seen in one frame."""

    category: Category
    type: str = Field(
        description="Lowercase noun: truck, van, car, motorcycle, person, dog, bag, weapon, "
        "smoke, fire. A pickup such as a Ford F150 is a truck."
    )
    color: str | None = Field(None, description="Main vehicle or object colour, lowercase")
    make_model: str | None = Field(
        None, description="For example 'Ford F150'. Use 'delivery' or 'fire' for such vehicles"
    )
    plate: str | None = Field(None, description="Licence plate if readable, uppercase")
    descriptor: str | None = Field(
        None, description="A person's visible clothing, lowercase, for example 'dark hoodie'"
    )
    role: Literal["staff", "courier"] | None = Field(
        None, description="Only when visible: guard or worker is staff, delivery person is courier"
    )
    action: Action = "present"
    count: int = 1


class Alert(BaseModel):
    alert_id: int = 0
    frame_id: int
    ts: datetime
    rule: str
    severity: Severity
    title: str
    context: str
    recommendation: str
    entity_id: str | None = None
    evidence: list[int] = []
