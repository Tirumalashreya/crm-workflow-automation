"""Automated tests for the AI-powered CRM Workflow Automation system."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from activity_logger import EVENT_CRM_CHECK_RUN, EVENT_FOLLOWUP_APPROVED, fetch_activity_logs
from ai_assistant import analyze_lead_with_gemini
from crm_workflow import run_crm_checks
from db import DEFAULT_CSV_PATH, init_db, load_leads
from duplicate_detector import detect_duplicates, normalize_email, normalize_phone
from followup_manager import approve_followup_date, evaluate_followups
from priority_engine import PRIORITY_HIGH, PRIORITY_LOW, PRIORITY_MEDIUM, evaluate_leads_priority


REFERENCE_DATE = date(2026, 12, 4)


def _sample_leads(tmp_path: Path) -> tuple[Path, list[dict]]:
    db_path = tmp_path / "test_crm.db"
    init_db(db_path=db_path, csv_path=DEFAULT_CSV_PATH)
    return db_path, load_leads(db_path=db_path)


def test_duplicate_detection_flags_l104_and_l105_without_deletion(tmp_path: Path) -> None:
    """Verify L-104 and L-105 are flagged as duplicates and all 5 leads remain intact."""
    _, leads = _sample_leads(tmp_path)
    groups, flags = detect_duplicates(leads)

    assert len(leads) == 5
    assert len(groups) == 1
    assert groups[0].lead_ids == ("L-104", "L-105")
    assert "email" in groups[0].matched_fields
    assert "phone" in groups[0].matched_fields

    assert flags["L-104"].is_duplicate is True
    assert flags["L-104"].matching_lead_ids == ("L-105",)
    assert flags["L-105"].is_duplicate is True
    assert flags["L-105"].matching_lead_ids == ("L-104",)
    assert flags["L-101"].is_duplicate is False
    assert flags["L-102"].is_duplicate is False
    assert flags["L-103"].is_duplicate is False


def test_email_and_phone_normalization() -> None:
    """Verify email and phone normalization handle whitespace, case, and punctuation."""
    assert normalize_email("  AARAV@PixelNest.IN ") == "aarav@pixelnest.in"
    assert normalize_email("a a r a v @pixelnest.in") == "aarav@pixelnest.in"
    assert normalize_email(None) == ""

    assert normalize_phone("+91 98765 43210") == "919876543210"
    assert normalize_phone("(+91) 98765-43210") == "919876543210"
    assert normalize_phone("91.98765.43210") == "919876543210"
    assert normalize_phone(None) == ""


def test_overdue_followup_flags_l101(tmp_path: Path) -> None:
    """Verify L-101 is flagged overdue because 2026-12-02 is earlier than 2026-12-04."""
    _, leads = _sample_leads(tmp_path)
    priorities = evaluate_leads_priority(leads)
    _, flags = detect_duplicates(leads)
    followups = evaluate_followups(
        leads=leads,
        priorities=priorities,
        duplicate_flags=flags,
        reference_date=REFERENCE_DATE,
    )

    assert followups["L-101"].status == "Overdue"
    assert followups["L-101"].days_overdue == 2
    assert followups["L-101"].current_followup == date(2026, 12, 2)
    assert followups["L-104"].status == "Scheduled"
    assert followups["L-104"].current_followup == date(2026, 12, 5)


def test_missing_followups_identified_for_l102_l103_l105(tmp_path: Path) -> None:
    """Verify L-102, L-103, and L-105 are identified as having no follow-up date."""
    _, leads = _sample_leads(tmp_path)
    priorities = evaluate_leads_priority(leads)
    _, flags = detect_duplicates(leads)
    followups = evaluate_followups(
        leads=leads,
        priorities=priorities,
        duplicate_flags=flags,
        reference_date=REFERENCE_DATE,
    )

    missing_ids = sorted(
        lead_id for lead_id, rec in followups.items() if rec.status == "Missing"
    )
    assert missing_ids == ["L-102", "L-103", "L-105"]
    for lead_id in missing_ids:
        assert followups[lead_id].suggested_date is not None
        assert followups[lead_id].suggested_date >= REFERENCE_DATE


def test_low_urgency_and_deterministic_priorities(tmp_path: Path) -> None:
    """Verify L-103 receives Low priority while high-intent leads rank High."""
    _, leads = _sample_leads(tmp_path)
    priorities = evaluate_leads_priority(leads)

    assert priorities["L-103"].priority == PRIORITY_LOW
    assert "next quarter" in priorities["L-103"].reason.lower()
    assert priorities["L-101"].priority == PRIORITY_HIGH
    assert priorities["L-104"].priority == PRIORITY_HIGH
    assert priorities["L-102"].priority == PRIORITY_MEDIUM


def test_existing_followups_not_overwritten_and_approval_updates_only_target(
    tmp_path: Path,
) -> None:
    """Verify CRM checks preserve existing dates and approvals update only one lead."""
    db_path = tmp_path / "approval_crm.db"

    class DummyClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "summary": "Customer inquired about services.",
                            "buying_intent": "Medium",
                            "suggested_next_action": "Follow up with availability.",
                            "reason": "Active inquiry.",
                        }
                    )
                )

    run_crm_checks(
        db_path=db_path,
        csv_path=DEFAULT_CSV_PATH,
        reference_date=REFERENCE_DATE,
        run_ai=True,
        client=DummyClient(),
    )

    before_leads = {lead["lead_id"]: lead for lead in load_leads(db_path=db_path)}
    assert before_leads["L-101"]["next_followup"] == "2026-12-02"
    assert before_leads["L-104"]["next_followup"] == "2026-12-05"
    assert before_leads["L-102"]["next_followup"] == ""

    prev_val, new_val = approve_followup_date(
        lead_id="L-102",
        approved_date="2026-12-05",
        db_path=db_path,
        reason="Confirm studio availability for 4 sessions",
    )
    assert prev_val == "Not set"
    assert new_val == "2026-12-05"

    after_leads = {lead["lead_id"]: lead for lead in load_leads(db_path=db_path)}
    assert after_leads["L-102"]["next_followup"] == "2026-12-05"
    assert after_leads["L-101"]["next_followup"] == "2026-12-02"
    assert after_leads["L-103"]["next_followup"] == ""
    assert after_leads["L-104"]["next_followup"] == "2026-12-05"
    assert after_leads["L-105"]["next_followup"] == ""

    approval_logs = fetch_activity_logs(
        db_path=db_path, event_type=EVENT_FOLLOWUP_APPROVED
    )
    assert len(approval_logs) == 1
    assert approval_logs[0]["lead_id"] == "L-102"


def test_ai_api_failure_and_rate_limit_keep_crm_checks_working(tmp_path: Path) -> None:
    """Simulate a Gemini API 429 rate-limit error and confirm deterministic CRM checks succeed."""
    db_path = tmp_path / "rate_limit_crm.db"

    class RateLimitedClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for Gemini API.")

    ai_failure = analyze_lead_with_gemini(
        lead_name="Kabir Shah",
        company="BrightPath Consulting",
        lead_status="Qualified",
        latest_note="Wants a demo by Monday, December 7.",
        last_contact_date="2026-12-01",
        client=RateLimitedClient(),
    )
    assert ai_failure.success is False
    assert ai_failure.error_type == "rate_limit"
    assert "rate limit" in ai_failure.error_message.lower()

    report = run_crm_checks(
        db_path=db_path,
        csv_path=DEFAULT_CSV_PATH,
        reference_date=REFERENCE_DATE,
        run_ai=True,
        client=RateLimitedClient(),
    )
    assert report.total_leads == 5
    assert report.high_priority_count == 2
    assert report.overdue_count == 1
    assert report.missing_followup_count == 3
    assert report.duplicate_record_count == 2
    assert len(report.ai_errors) == 5

    crm_logs = fetch_activity_logs(db_path=db_path, event_type=EVENT_CRM_CHECK_RUN)
    assert len(crm_logs) == 1


def test_ai_invalid_json_handled_gracefully() -> None:
    """Verify malformed JSON from Gemini returns a clean error without raising."""

    class BrokenJsonClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                return SimpleNamespace(text="{not valid json")

    result = analyze_lead_with_gemini(
        lead_name="Mira Joshi",
        company="EchoWorks",
        lead_status="New",
        latest_note="Needs a studio for 4 sessions next week.",
        last_contact_date="2026-12-04",
        client=BrokenJsonClient(),
    )
    assert result.success is False
    assert result.error_type == "invalid_json"
    assert "invalid structured output" in result.error_message.lower()
