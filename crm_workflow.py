"""End-to-end CRM workflow runner coordinating deterministic checks, AI analysis, and logging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from activity_logger import (
    EVENT_AI_ANALYSIS,
    EVENT_CRM_CHECK_RUN,
    EVENT_DUPLICATE_DETECTED,
    EVENT_OVERDUE_DETECTED,
    fetch_activity_logs,
    log_activity,
)
from ai_assistant import (
    AIAnalysisResult,
    analyze_lead_with_gemini,
    compute_note_hash,
    is_api_key_configured,
)
from db import (
    DEFAULT_CSV_PATH,
    DEFAULT_DB_PATH,
    get_cached_ai_analysis,
    init_db,
    load_leads,
    save_ai_analysis,
    sync_new_leads_from_csv,
)
from duplicate_detector import DuplicateGroup, LeadDuplicateFlag, detect_duplicates
from followup_manager import FollowUpRecommendation, evaluate_followups, get_reference_date
from priority_engine import PRIORITY_HIGH, PriorityAssessment, evaluate_leads_priority


@dataclass
class CRMCheckReport:
    """Complete snapshot produced by a CRM workflow run."""

    reference_date: date
    leads: list[dict[str, Any]]
    priorities: dict[str, PriorityAssessment]
    duplicate_groups: list[DuplicateGroup]
    duplicate_flags: dict[str, LeadDuplicateFlag]
    followups: dict[str, FollowUpRecommendation]
    ai_results: dict[str, AIAnalysisResult]
    ai_errors: dict[str, str]
    new_lead_ids: tuple[str, ...] = ()

    @property
    def total_leads(self) -> int:
        return len(self.leads)

    @property
    def high_priority_count(self) -> int:
        return sum(1 for item in self.priorities.values() if item.priority == PRIORITY_HIGH)

    @property
    def overdue_count(self) -> int:
        return sum(1 for item in self.followups.values() if item.status == "Overdue")

    @property
    def missing_followup_count(self) -> int:
        return sum(1 for item in self.followups.values() if item.status == "Missing")

    @property
    def duplicate_record_count(self) -> int:
        return sum(1 for item in self.duplicate_flags.values() if item.is_duplicate)


def run_deterministic_checks(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    csv_path: Path | str = DEFAULT_CSV_PATH,
    reference_date: date | str | None = None,
    sync_csv: bool = True,
) -> CRMCheckReport:
    """Load latest leads and run deterministic priority, duplicate, and follow-up checks."""
    init_db(db_path=db_path, csv_path=csv_path)
    new_ids: list[str] = []
    if sync_csv and Path(csv_path).exists():
        new_ids = sync_new_leads_from_csv(db_path=db_path, csv_path=csv_path)

    ref_date = get_reference_date(reference_date)
    leads = load_leads(db_path=db_path)
    priorities = evaluate_leads_priority(leads)
    duplicate_groups, duplicate_flags = detect_duplicates(leads)
    followups = evaluate_followups(
        leads=leads,
        priorities=priorities,
        duplicate_flags=duplicate_flags,
        reference_date=ref_date,
    )

    return CRMCheckReport(
        reference_date=ref_date,
        leads=leads,
        priorities=priorities,
        duplicate_groups=duplicate_groups,
        duplicate_flags=duplicate_flags,
        followups=followups,
        ai_results={},
        ai_errors={},
        new_lead_ids=tuple(new_ids),
    )


def analyze_single_lead(
    lead: dict[str, Any],
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    force_refresh: bool = False,
    client: Any | None = None,
    log_result: bool = True,
) -> AIAnalysisResult:
    """Analyze a single lead note with SQLite caching and persistent activity logging."""
    lead_id = str(lead.get("lead_id", "")).strip()
    lead_name = str(lead.get("name", "")).strip()
    company = str(lead.get("company", "")).strip()
    lead_status = str(lead.get("status", "")).strip()
    latest_note = str(lead.get("notes", "")).strip()
    last_contact = str(lead.get("last_contact", "")).strip()

    note_hash = compute_note_hash(
        lead_name=lead_name,
        company=company,
        lead_status=lead_status,
        latest_note=latest_note,
        last_contact_date=last_contact,
    )

    if not force_refresh:
        cached = get_cached_ai_analysis(lead_id=lead_id, note_hash=note_hash, db_path=db_path)
        if cached is not None:
            return cached

    result = analyze_lead_with_gemini(
        lead_name=lead_name,
        company=company,
        lead_status=lead_status,
        latest_note=latest_note,
        last_contact_date=last_contact,
        client=client,
    )

    if result.success:
        save_ai_analysis(lead_id=lead_id, result=result, db_path=db_path)
        if log_result:
            log_activity(
                event_type=EVENT_AI_ANALYSIS,
                lead_id=lead_id,
                summary=(
                    f"AI analysis completed for {lead_id} ({lead_name}): "
                    f"intent={result.buying_intent}."
                ),
                details={
                    "model": result.model_name,
                    "buying_intent": result.buying_intent,
                    "suggested_next_action": result.suggested_next_action,
                },
                db_path=db_path,
            )
    elif log_result:
        log_activity(
            event_type=EVENT_AI_ANALYSIS,
            lead_id=lead_id,
            summary=f"AI analysis unavailable for {lead_id} ({result.error_type}).",
            details={"error_type": result.error_type, "error_message": result.error_message},
            db_path=db_path,
        )

    return result


def run_crm_checks(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    csv_path: Path | str = DEFAULT_CSV_PATH,
    reference_date: date | str | None = None,
    run_ai: bool = True,
    force_refresh_ai: bool = False,
    client: Any | None = None,
) -> CRMCheckReport:
    """Execute the full CRM check pipeline and persist audit entries to SQLite."""
    report = run_deterministic_checks(
        db_path=db_path,
        csv_path=csv_path,
        reference_date=reference_date,
    )

    if run_ai:
        if client is None and not is_api_key_configured():
            missing_msg = (
                "GEMINI_API_KEY is not configured. Add your key in .env to enable AI lead analysis. "
                "Deterministic CRM checks continue to work normally."
            )
            for lead in report.leads:
                lead_id = str(lead["lead_id"])
                err_res = AIAnalysisResult(
                    success=False,
                    error_type="missing_api_key",
                    error_message=missing_msg,
                )
                report.ai_results[lead_id] = err_res
                report.ai_errors[lead_id] = missing_msg
            log_activity(
                event_type=EVENT_AI_ANALYSIS,
                summary="AI analysis skipped: GEMINI_API_KEY is not configured.",
                details={"error_type": "missing_api_key", "error_message": missing_msg},
                db_path=db_path,
            )
        else:
            for lead in report.leads:
                lead_id = str(lead["lead_id"])
                ai_res = analyze_single_lead(
                    lead,
                    db_path=db_path,
                    force_refresh=force_refresh_ai,
                    client=client,
                    log_result=True,
                )
                report.ai_results[lead_id] = ai_res
                if not ai_res.success:
                    report.ai_errors[lead_id] = ai_res.error_message

    if report.duplicate_groups:
        dup_summary = ", ".join("/".join(group.lead_ids) for group in report.duplicate_groups)
        summary_text = f"Detected {len(report.duplicate_groups)} duplicate group(s): {dup_summary}."
        prev_dup_logs = fetch_activity_logs(
            db_path=db_path, event_type=EVENT_DUPLICATE_DETECTED, limit=1
        )
        if not prev_dup_logs or prev_dup_logs[0]["summary"] != summary_text:
            log_activity(
                event_type=EVENT_DUPLICATE_DETECTED,
                summary=summary_text,
                details={
                    "groups": [
                        {
                            "group_id": g.group_id,
                            "lead_ids": list(g.lead_ids),
                            "reason": g.explanation,
                        }
                        for g in report.duplicate_groups
                    ]
                },
                db_path=db_path,
            )

    overdue_leads = [rec for rec in report.followups.values() if rec.status == "Overdue"]
    if overdue_leads:
        overdue_ids = ", ".join(rec.lead_id for rec in overdue_leads)
        overdue_summary = f"Detected {len(overdue_leads)} overdue follow-up(s): {overdue_ids}."
        prev_overdue_logs = fetch_activity_logs(
            db_path=db_path, event_type=EVENT_OVERDUE_DETECTED, limit=1
        )
        if not prev_overdue_logs or prev_overdue_logs[0]["summary"] != overdue_summary:
            log_activity(
                event_type=EVENT_OVERDUE_DETECTED,
                summary=overdue_summary,
                details={
                    "overdue": [
                        {
                            "lead_id": rec.lead_id,
                            "current_followup": rec.current_followup.isoformat()
                            if rec.current_followup
                            else "Not set",
                            "days_overdue": rec.days_overdue,
                        }
                        for rec in overdue_leads
                    ]
                },
                db_path=db_path,
            )

    log_activity(
        event_type=EVENT_CRM_CHECK_RUN,
        summary=(
            f"CRM checks completed for {report.reference_date.isoformat()}: "
            f"{report.total_leads} leads, {report.high_priority_count} high-priority, "
            f"{report.overdue_count} overdue, {report.missing_followup_count} missing follow-up, "
            f"{report.duplicate_record_count} duplicate record(s)."
        ),
        details={
            "reference_date": report.reference_date.isoformat(),
            "total_leads": report.total_leads,
            "high_priority_count": report.high_priority_count,
            "overdue_count": report.overdue_count,
            "missing_followup_count": report.missing_followup_count,
            "duplicate_record_count": report.duplicate_record_count,
            "ai_errors_count": len(report.ai_errors),
        },
        db_path=db_path,
    )

    return report
