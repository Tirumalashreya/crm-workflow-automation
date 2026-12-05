"""Gemini-powered AI lead assistant.

Analyzes free-text customer notes using Google's Gemini API and returns
validated structured JSON recommendations. Fails gracefully when the API key is
missing, rate-limited, or unavailable so deterministic CRM workflows continue.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, field_validator


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
PLACEHOLDER_KEYS = {"", "your_api_key_here", "replace_me"}


class LeadAIOutput(BaseModel):
    """Schema enforced on Gemini structured JSON responses."""

    summary: str = Field(..., min_length=5, description="1-2 sentence summary of requirement")
    buying_intent: Literal["High", "Medium", "Low"]
    suggested_next_action: str = Field(..., min_length=5, description="One practical next action")
    reason: str = Field(..., min_length=5, description="Why this action is recommended")

    @field_validator("summary", "suggested_next_action", "reason")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


@dataclass(frozen=True)
class AIAnalysisResult:
    """Result container returned to callers, including graceful error details."""

    success: bool
    summary: str = ""
    buying_intent: str = ""
    suggested_next_action: str = ""
    reason: str = ""
    model_name: str = ""
    note_hash: str = ""
    from_cache: bool = False
    error_message: str = ""
    error_type: str = ""


def resolve_model_name(model_name: str | None = None) -> str:
    """Resolve the configured Gemini model name."""
    load_dotenv()
    if model_name and model_name.strip():
        return model_name.strip()
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def is_api_key_configured(api_key: str | None = None) -> bool:
    """Return True if a non-placeholder Gemini API key is available."""
    load_dotenv()
    key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    return key.lower() not in PLACEHOLDER_KEYS


def compute_note_hash(
    lead_name: str,
    company: str,
    lead_status: str,
    latest_note: str,
    last_contact_date: str,
    model_name: str | None = None,
) -> str:
    """Compute a deterministic hash for caching AI analysis per lead input state."""
    resolved_model = resolve_model_name(model_name)
    payload = "|".join(
        [
            lead_name.strip(),
            company.strip(),
            lead_status.strip(),
            latest_note.strip(),
            last_contact_date.strip(),
            resolved_model,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_prompt(
    lead_name: str,
    company: str,
    lead_status: str,
    latest_note: str,
    last_contact_date: str,
) -> str:
    """Construct a focused CRM analysis prompt for Gemini."""
    return (
        "You are an experienced B2B sales operations assistant.\n"
        "Analyze the CRM lead below and return ONLY valid JSON matching the schema.\n"
        "Do not invent facts that are not in the lead details.\n\n"
        f"Lead Name: {lead_name}\n"
        f"Company: {company}\n"
        f"Lead Status: {lead_status}\n"
        f"Last Contact Date: {last_contact_date or 'Unknown'}\n"
        f"Latest Customer Note: {latest_note or 'No notes recorded'}\n\n"
        "Return JSON with exact keys:\n"
        '- "summary": One or two sentence summary of the customer\'s requirement.\n'
        '- "buying_intent": Exactly one of "High", "Medium", or "Low".\n'
        '- "suggested_next_action": One practical, specific action for the salesperson.\n'
        '- "reason": Concise explanation of why this action is recommended.'
    )


def _strip_code_fences(raw_text: str) -> str:
    """Remove markdown JSON code fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _classify_api_error(exc: Exception) -> tuple[str, str]:
    """Map Gemini SDK / HTTP errors to a safe, user-friendly error message."""
    raw = str(exc)
    lower = raw.lower()
    if "429" in lower or "rate" in lower or "quota" in lower or "resource_exhausted" in lower:
        return (
            "rate_limit",
            "Gemini API rate limit or quota exceeded. Deterministic CRM checks remain active; please retry shortly.",
        )
    if "401" in lower or "403" in lower or "api_key" in lower or "permission" in lower:
        return (
            "api_auth_error",
            "Gemini API authentication failed. Verify GEMINI_API_KEY in your .env file.",
        )
    return (
        "api_error",
        f"Gemini API request failed ({type(exc).__name__}). Deterministic CRM checks remain active.",
    )


def analyze_lead_with_gemini(
    lead_name: str,
    company: str,
    lead_status: str,
    latest_note: str,
    last_contact_date: str,
    *,
    model_name: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> AIAnalysisResult:
    """Analyze a lead's note with Gemini and return structured recommendations.

    Args:
        lead_name: Full name of the contact.
        company: Organization name.
        lead_status: Current CRM stage (e.g., New, Contacted, Qualified).
        latest_note: Free-text customer note.
        last_contact_date: Last contact date string.
        model_name: Optional Gemini model override.
        api_key: Optional API key override (defaults to ``GEMINI_API_KEY`` env var).
        client: Optional injected Gemini client (primarily for unit testing).

    Returns:
        ``AIAnalysisResult`` with ``success=True`` on valid output or ``success=False``
        and a clear non-fatal ``error_message`` on failure.
    """
    load_dotenv()
    resolved_model = resolve_model_name(model_name)
    note_hash = compute_note_hash(
        lead_name=lead_name,
        company=company,
        lead_status=lead_status,
        latest_note=latest_note,
        last_contact_date=last_contact_date,
        model_name=resolved_model,
    )

    if client is None:
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if resolved_key.lower() in PLACEHOLDER_KEYS:
            return AIAnalysisResult(
                success=False,
                model_name=resolved_model,
                note_hash=note_hash,
                error_type="missing_api_key",
                error_message=(
                    "GEMINI_API_KEY is not configured. Add your key in .env to enable AI lead analysis. "
                    "Deterministic CRM checks continue to work normally."
                ),
            )
        client = genai.Client(api_key=resolved_key)

    prompt = _build_prompt(
        lead_name=lead_name,
        company=company,
        lead_status=lead_status,
        latest_note=latest_note,
        last_contact_date=last_contact_date,
    )

    try:
        response = client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=LeadAIOutput,
            ),
        )
    except genai_errors.APIError as exc:
        err_type, err_msg = _classify_api_error(exc)
        return AIAnalysisResult(
            success=False,
            model_name=resolved_model,
            note_hash=note_hash,
            error_type=err_type,
            error_message=err_msg,
        )
    except Exception as exc:
        err_type, err_msg = _classify_api_error(exc)
        return AIAnalysisResult(
            success=False,
            model_name=resolved_model,
            note_hash=note_hash,
            error_type=err_type,
            error_message=err_msg,
        )

    raw_text = getattr(response, "text", None)
    if not raw_text or not str(raw_text).strip():
        return AIAnalysisResult(
            success=False,
            model_name=resolved_model,
            note_hash=note_hash,
            error_type="invalid_json",
            error_message="Gemini returned an empty response instead of structured JSON.",
        )

    try:
        parsed_json = json.loads(_strip_code_fences(str(raw_text)))
        validated = LeadAIOutput.model_validate(parsed_json)
    except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
        return AIAnalysisResult(
            success=False,
            model_name=resolved_model,
            note_hash=note_hash,
            error_type="invalid_json",
            error_message=f"Gemini returned invalid structured output: {exc}",
        )

    return AIAnalysisResult(
        success=True,
        summary=validated.summary,
        buying_intent=validated.buying_intent,
        suggested_next_action=validated.suggested_next_action,
        reason=validated.reason,
        model_name=resolved_model,
        note_hash=note_hash,
        from_cache=False,
    )
