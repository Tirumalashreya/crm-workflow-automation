"""Follow-up reminder and human-approval scheduling engine.

Identifies overdue and missing follow-ups using Python datetime relative to a
configurable reference date (defaulting to December 4, 2026 for assignment
reproducibility). Never overwrites existing follow-up dates automatically.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

from activity_logger import EVENT_FOLLOWUP_APPROVED, log_activity
from db import DEFAULT_DB_PATH, update_lead_followup
from duplicate_detector import LeadDuplicateFlag
from priority_engine import PRIORITY_HIGH, PRIORITY_LOW, PriorityAssessment


DEFAULT_REFERENCE_DATE = date(2026, 12, 4)
EMPTY_DATE_MARKERS = {"", "none", "nan", "nat", "not set", "n/a", "null"}


@dataclass(frozen=True)
class FollowUpRecommendation:
    """Follow-up audit result and suggested action for a single lead."""

    lead_id: str
    lead_name: str
    company: str
    current_followup: date | None
    status: str
    days_overdue: int
    suggested_date: date | None
    suggested_action: str
    requires_approval: bool


def get_reference_date(override: date | str | None = None) -> date:
    """Resolve the reference 'today' date from override, environment, or default."""
    if isinstance(override, date):
        return override
    if isinstance(override, str) and override.strip():
        return _resolve_date_token(override.strip())

    env_value = os.getenv("CRM_REFERENCE_DATE", "").strip()
    if env_value:
        return _resolve_date_token(env_value)
    return DEFAULT_REFERENCE_DATE


def _resolve_date_token(token: str) -> date:
    if token.lower() == "today":
        return date.today()
    parsed = parse_followup_date(token)
    if parsed is None:
        raise ValueError(f"Invalid reference date value: {token!r}")
    return parsed


def parse_followup_date(value: Any) -> date | None:
    """Parse a date string or date object into a ``datetime.date``, or ``None`` if unset."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    text = str(value).strip()
    if text.lower() in EMPTY_DATE_MARKERS:
        return None

    for fmt in ("%Y-%m-%d", "%d %b %Y", "%B %d, %Y", "%d %B %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue

    raise ValueError(f"Unrecognized date format: {value!r}")


def format_date_iso(value: date | None) -> str:
    """Format a date as YYYY-MM-DD or return 'Not set'."""
    return value.isoformat() if value else "Not set"


def evaluate_followups(
    leads: list[Mapping[str, Any]],
    priorities: Mapping[str, PriorityAssessment] | None = None,
    duplicate_flags: Mapping[str, LeadDuplicateFlag] | None = None,
    reference_date: date | str | None = None,
) -> dict[str, FollowUpRecommendation]:
    """Audit all leads for overdue or missing follow-up dates and build suggestions.

    Existing follow-up dates are never modified by this function.
    """
    ref_date = get_reference_date(reference_date)
    recommendations: dict[str, FollowUpRecommendation] = {}

    for lead in leads:
        lead_id = str(lead.get("lead_id", "")).strip()
        lead_name = str(lead.get("name", "")).strip()
        company = str(lead.get("company", "")).strip()
        current_date = parse_followup_date(lead.get("next_followup"))

        priority_level = (
            priorities[lead_id].priority if priorities and lead_id in priorities else PRIORITY_HIGH
        )
        dup_flag = duplicate_flags.get(lead_id) if duplicate_flags else None
        is_duplicate = bool(dup_flag and dup_flag.is_duplicate)

        if current_date is not None and current_date < ref_date:
            days_overdue = (ref_date - current_date).days
            suggested_date = ref_date
            if priority_level == PRIORITY_HIGH:
                suggested_action = (
                    f"Overdue by {days_overdue} day(s). Reach out today ({ref_date.isoformat()}) "
                    "to confirm next steps and prevent deal slippage."
                )
            else:
                suggested_action = (
                    f"Overdue by {days_overdue} day(s). Send a brief check-in today "
                    f"({ref_date.isoformat()}) to re-engage."
                )
            recommendations[lead_id] = FollowUpRecommendation(
                lead_id=lead_id,
                lead_name=lead_name,
                company=company,
                current_followup=current_date,
                status="Overdue",
                days_overdue=days_overdue,
                suggested_date=suggested_date,
                suggested_action=suggested_action,
                requires_approval=True,
            )
            continue

        if current_date is None:
            if is_duplicate:
                others = ", ".join(dup_flag.matching_lead_ids) if dup_flag else ""
                suggested_date = ref_date + timedelta(days=1)
                suggested_action = (
                    f"Missing follow-up date on duplicate record (matches {others}). "
                    "Review duplicate pair first, then align on one outreach."
                )
            elif priority_level == PRIORITY_HIGH:
                suggested_date = ref_date
                suggested_action = (
                    f"High-priority lead with no follow-up set. Contact today ({ref_date.isoformat()})."
                )
            elif priority_level == PRIORITY_LOW:
                suggested_date = ref_date + timedelta(days=7)
                suggested_action = (
                    "Send requested portfolio/intro materials and schedule a low-touch "
                    f"check-in for {suggested_date.isoformat()}."
                )
            else:
                suggested_date = ref_date + timedelta(days=1)
                suggested_action = (
                    "Confirm availability/requirements and schedule initial follow-up for "
                    f"{suggested_date.isoformat()}."
                )

            recommendations[lead_id] = FollowUpRecommendation(
                lead_id=lead_id,
                lead_name=lead_name,
                company=company,
                current_followup=None,
                status="Missing",
                days_overdue=0,
                suggested_date=suggested_date,
                suggested_action=suggested_action,
                requires_approval=True,
            )
            continue

        recommendations[lead_id] = FollowUpRecommendation(
            lead_id=lead_id,
            lead_name=lead_name,
            company=company,
            current_followup=current_date,
            status="Scheduled",
            days_overdue=0,
            suggested_date=None,
            suggested_action=(
                f"Follow-up already scheduled for {current_date.isoformat()}. No change needed."
            ),
            requires_approval=False,
        )

    return recommendations


def approve_followup_date(
    lead_id: str,
    approved_date: date | str,
    db_path: Path | str = DEFAULT_DB_PATH,
    reason: str = "",
) -> tuple[str, str]:
    """Persist a human-approved follow-up date for a single lead and log the change.

    Args:
        lead_id: Target lead identifier.
        approved_date: Newly approved follow-up date (``date`` or parseable string).
        db_path: SQLite database path.
        reason: Optional context recorded in the activity log.

    Returns:
        Tuple of ``(previous_date_display, approved_date_iso)``.
    """
    parsed = parse_followup_date(approved_date)
    if parsed is None:
        raise ValueError("Approved follow-up date cannot be empty.")

    approved_iso = parsed.isoformat()
    previous_raw, updated_iso = update_lead_followup(
        lead_id=lead_id,
        new_followup_iso=approved_iso,
        db_path=db_path,
    )
    previous_display = previous_raw if previous_raw else "Not set"

    log_activity(
        event_type=EVENT_FOLLOWUP_APPROVED,
        lead_id=lead_id,
        summary=(
            f"Approved follow-up date for {lead_id}: {previous_display} -> {updated_iso}"
        ),
        details={
            "previous_followup": previous_display,
            "approved_followup": updated_iso,
            "reason": reason,
        },
        db_path=db_path,
    )
    return previous_display, updated_iso
