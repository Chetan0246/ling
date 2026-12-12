"""Explicit task state and evidence-gated completion for one user turn."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NotRequired

from langchain.agents.middleware.types import AgentState

PLANNING, EXECUTING, VERIFYING, REPAIRING = "planning", "executing", "verifying", "repairing"
DONE, BLOCKED, UNVERIFIED = "done", "blocked", "unverified"
PENDING, ACTIVE = "pending", "active"


class LingState(AgentState, total=False):
    """Checkpointed agent state with one extra channel for the current task."""

    task: NotRequired[dict[str, Any]]


@dataclass
class Step:
    title: str
    status: str = PENDING

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "status": self.status}


@dataclass
class Criterion:
    text: str
    satisfied: bool = False
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "satisfied": self.satisfied, "evidence": self.evidence}


@dataclass
class TaskState:
    """Objective, plan, and verification status for the current run."""

    objective: str = ""
    criteria: list[Criterion] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    status: str = PLANNING
    attempts: int = 0
    changed: list[str] = field(default_factory=list)
    reason: str = ""

    @classmethod
    def from_objective(cls, objective: str) -> TaskState:
        """Decompose a request deterministically so simple turns cost no extra model call."""
        steps = [
            Step("Inspect the workspace and plan the change"),
            Step("Implement the requested change"),
            Step("Verify the result with discovered checks"),
        ]
        steps[0].status = ACTIVE
        criteria = [Criterion("Discovered checks exit 0 after the last edit")]
        return cls(objective=objective.strip(), steps=steps, criteria=criteria)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TaskState:
        if not isinstance(data, dict):
            return cls()
        try:
            attempts = int(data.get("attempts", 0) or 0)
        except (TypeError, ValueError):
            attempts = 0
        criteria = [
            Criterion(
                text=str(item.get("text", "")),
                satisfied=bool(item.get("satisfied", False)),
                evidence=str(item.get("evidence", "")),
            )
            for item in data.get("criteria", []) or []
            if isinstance(item, dict)
        ]
        steps = [
            Step(title=str(item.get("title", "")), status=str(item.get("status", PENDING)))
            for item in data.get("steps", []) or []
            if isinstance(item, dict)
        ]
        return cls(
            objective=str(data.get("objective", "")),
            criteria=criteria,
            steps=steps,
            status=str(data.get("status", PLANNING)),
            attempts=attempts,
            changed=[str(item) for item in data.get("changed", []) or []],
            reason=str(data.get("reason", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "criteria": [c.to_dict() for c in self.criteria],
            "steps": [s.to_dict() for s in self.steps],
            "status": self.status,
            "attempts": self.attempts,
            "changed": self.changed,
            "reason": self.reason,
        }

    def start_step(self) -> Step | None:
        """Activate the first pending step and return it."""
        for step in self.steps:
            if step.status == ACTIVE:
                return step
        for step in self.steps:
            if step.status == PENDING:
                step.status = ACTIVE
                return step
        return None

    def complete_step(self) -> None:
        for step in self.steps:
            if step.status == ACTIVE:
                step.status = "done"
                return

    def mark_changed(self, paths: list[str]) -> None:
        self.changed = sorted(set(self.changed) | set(paths))

    def finish(self, status: str, reason: str) -> TaskState:
        self.status = status
        self.reason = reason
        if status == DONE:
            self.complete_step()
            for criterion in self.criteria:
                criterion.satisfied = True
        return self

    def summary(self) -> str:
        lines = [f"Objective: {self.objective or '(none)'}", f"Status: {self.status}"]
        if self.reason:
            lines.append(f"Reason: {self.reason}")
        lines.append(f"Attempts: {self.attempts}")
        if self.steps:
            lines.append("Steps:")
            lines.extend(f"  [{step.status}] {step.title}" for step in self.steps)
        if self.criteria:
            lines.append("Acceptance criteria:")
            for criterion in self.criteria:
                mark = "x" if criterion.satisfied else " "
                note = f" ({criterion.evidence})" if criterion.evidence else ""
                lines.append(f"  [{mark}] {criterion.text}{note}")
        if self.changed:
            lines.append("Changed: " + ", ".join(self.changed))
        return "\n".join(lines)


@dataclass
class Evidence:
    """One verification command executed after the most recent mutation."""

    command: str
    exit: int
    output: str = ""

    @property
    def executed(self) -> bool:
        """False when discovery, sandboxing, or timeouts prevented a real run."""
        return self.exit >= 0

    @property
    def passed(self) -> bool:
        return self.exit == 0


def gate(state: TaskState, evidence: list[Evidence]) -> tuple[str, str]:
    """Return (status, reason) from recorded evidence only, never from assistant prose."""
    if not state.changed:
        return DONE, "no built-in changes"
    if not evidence:
        return UNVERIFIED, "no checks ran after the last change"
    if any(not item.executed for item in evidence):
        return UNVERIFIED, "checks did not execute (no tests collected or sandbox unavailable)"
    if not evidence[-1].passed:
        return UNVERIFIED, f"checks failed: {evidence[-1].command}"
    return DONE, f"verified: {evidence[-1].command}"
