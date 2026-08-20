from enum import Enum
from pathlib import Path
from pydantic import BaseModel, Field


class Decision(str, Enum):
    PASS = "pass"
    REVIEW = "review"
    BLOCK = "block"


class GuardMetrics(BaseModel):
    mask_coverage: float
    outside_mask_mae: float
    edge_shift_px: float
    depth_consistency: float | None = None


class GuardReport(BaseModel):
    decision: Decision
    metrics: GuardMetrics
    reasons: list[str] = Field(default_factory=list)


class EditResult(BaseModel):
    run_id: str
    output_path: Path
    report: GuardReport
    model_id: str
    lora_path: str | None = None
