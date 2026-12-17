"""Real-time execution trace recorder for explainable multi-agent workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import time
from typing import Any, Dict, List, Optional


@dataclass
class TraceStep:
    """Represents a single verified backend execution step."""

    step_number: int
    stage: str
    actor: str
    description: str
    timestamp: str
    elapsed_ms: int
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExecutionTrace:
    """Collects actual runtime events as a query flows through BankAI."""

    def __init__(self) -> None:
        self._start_time = time.perf_counter()
        self.steps: List[TraceStep] = []

    def add_step(
        self,
        stage: str,
        actor: str,
        description: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> TraceStep:
        """Append a real execution event with timing and optional structured metadata."""
        elapsed_ms = int((time.perf_counter() - self._start_time) * 1000)
        step = TraceStep(
            step_number=len(self.steps) + 1,
            stage=stage,
            actor=actor,
            description=description,
            timestamp=datetime.now().strftime("%H:%M:%S.%f")[:-3],
            elapsed_ms=elapsed_ms,
            details=details or {},
        )
        self.steps.append(step)
        return step

    def to_list(self) -> List[Dict[str, Any]]:
        """Serialize all recorded steps for UI rendering or logging."""
        return [step.to_dict() for step in self.steps]
