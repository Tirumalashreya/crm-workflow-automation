"""Deterministic lead priority classification engine.

Classifies CRM leads into High, Medium, or Low priority using explainable
rule-based matching on buying intent, urgency, and lead status.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


PRIORITY_HIGH = "High"
PRIORITY_MEDIUM = "Medium"
PRIORITY_LOW = "Low"

ATTENTION_LEVELS = {
    PRIORITY_HIGH: "Immediate (Same Day)",
    PRIORITY_MEDIUM: "Standard (Within 24-48 Hours)",
    PRIORITY_LOW: "Nurture (Scheduled Follow-up)",
}

HIGH_INTENT_SIGNALS: tuple[tuple[str, str], ...] = (
    ("demo", "requested a product demo"),
    ("pricing", "asked for pricing"),
    ("quote", "requested a quote"),
    ("proposal", "requested a proposal"),
    ("decision-maker", "decision-maker is involved"),
    ("decision maker", "decision-maker is involved"),
    ("urgent", "flagged as urgent"),
    ("asap", "requested immediate turnaround"),
    ("by monday", "has a near-term deadline"),
    ("by tuesday", "has a near-term deadline"),
    ("by wednesday", "has a near-term deadline"),
    ("by thursday", "has a near-term deadline"),
    ("by friday", "has a near-term deadline"),
    ("deadline", "has an explicit deadline"),
    ("per month", "indicated recurring volume requirement"),
    ("episodes per month", "specified recurring monthly volume"),
    ("ready to buy", "ready to purchase"),
)

LOW_URGENCY_SIGNALS: tuple[tuple[str, str], ...] = (
    ("next quarter", "timeline is next quarter"),
    ("next year", "timeline is next year"),
    ("exploring options", "currently exploring options"),
    ("exploring", "still in exploratory stage"),
    ("researching", "currently researching options"),
    ("distant future", "distant future timeline"),
    ("just looking", "browsing without immediate need"),
    ("no rush", "no immediate deadline"),
    ("portfolio", "asked for general portfolio materials"),
)

MEDIUM_INTENT_SIGNALS: tuple[tuple[str, str], ...] = (
    ("needs ", "stated an active requirement"),
    ("need ", "stated an active requirement"),
    ("availability", "asked about availability"),
    ("next week", "near-term scheduling window (next week)"),
    ("sessions", "has a concrete session requirement"),
    ("submitted the form", "submitted a repeat inbound form"),
    ("form again", "submitted the inquiry form again"),
    ("interested", "expressed active interest"),
    ("looking for", "actively looking for a solution"),
    ("schedule", "wants to schedule a session or call"),
    ("book", "wants to book services"),
)


@dataclass(frozen=True)
class PriorityAssessment:
    """Structured result of deterministic lead priority evaluation."""

    lead_id: str
    priority: str
    reason: str
    recommended_attention_level: str


def _collect_matches(text: str, signals: tuple[tuple[str, str], ...]) -> list[str]:
    """Return unique human-readable reasons for matching keywords in lowercased text."""
    reasons: list[str] = []
    for keyword, description in signals:
        if keyword in text and description not in reasons:
            reasons.append(description)
    return reasons


def assess_lead_priority(lead: Mapping[str, Any]) -> PriorityAssessment:
    """Assign High, Medium, or Low priority to a single lead record.

    Args:
        lead: Mapping containing at least ``lead_id``, ``notes``, and ``status``.

    Returns:
        A ``PriorityAssessment`` with deterministic priority, reason, and
        recommended attention level.
    """
    lead_id = str(lead.get("lead_id", "")).strip()
    notes = str(lead.get("notes") or "").strip()
    status = str(lead.get("status") or "").strip()
    notes_lower = notes.lower()
    status_lower = status.lower()

    high_reasons = _collect_matches(notes_lower, HIGH_INTENT_SIGNALS)
    low_reasons = _collect_matches(notes_lower, LOW_URGENCY_SIGNALS)
    medium_reasons = _collect_matches(notes_lower, MEDIUM_INTENT_SIGNALS)

    if high_reasons:
        if status_lower == "qualified" and "qualified lead status" not in high_reasons:
            high_reasons.append("lead status is Qualified")
        reason = "High buying intent and urgency: " + "; ".join(high_reasons) + "."
        return PriorityAssessment(
            lead_id=lead_id,
            priority=PRIORITY_HIGH,
            reason=reason,
            recommended_attention_level=ATTENTION_LEVELS[PRIORITY_HIGH],
        )

    if low_reasons:
        reason = "Low urgency / early-stage research: " + "; ".join(low_reasons) + "."
        return PriorityAssessment(
            lead_id=lead_id,
            priority=PRIORITY_LOW,
            reason=reason,
            recommended_attention_level=ATTENTION_LEVELS[PRIORITY_LOW],
        )

    if medium_reasons:
        reason = "Active inquiry without immediate purchase deadline: " + "; ".join(medium_reasons) + "."
        return PriorityAssessment(
            lead_id=lead_id,
            priority=PRIORITY_MEDIUM,
            reason=reason,
            recommended_attention_level=ATTENTION_LEVELS[PRIORITY_MEDIUM],
        )

    if status_lower == "qualified":
        return PriorityAssessment(
            lead_id=lead_id,
            priority=PRIORITY_MEDIUM,
            reason="Lead is Qualified and requires timely follow-up.",
            recommended_attention_level=ATTENTION_LEVELS[PRIORITY_MEDIUM],
        )

    if status_lower == "new":
        return PriorityAssessment(
            lead_id=lead_id,
            priority=PRIORITY_MEDIUM,
            reason="New inbound lead awaiting initial qualification.",
            recommended_attention_level=ATTENTION_LEVELS[PRIORITY_MEDIUM],
        )

    return PriorityAssessment(
        lead_id=lead_id,
        priority=PRIORITY_LOW,
        reason="No urgent buying signals detected in current lead notes.",
        recommended_attention_level=ATTENTION_LEVELS[PRIORITY_LOW],
    )


def evaluate_leads_priority(leads: list[Mapping[str, Any]]) -> dict[str, PriorityAssessment]:
    """Evaluate priority for a list of lead records keyed by ``lead_id``."""
    assessments: dict[str, PriorityAssessment] = {}
    for lead in leads:
        assessment = assess_lead_priority(lead)
        assessments[assessment.lead_id] = assessment
    return assessments
