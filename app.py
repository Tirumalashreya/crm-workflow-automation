"""Streamlit frontend for the CRM workflow assistant."""

from __future__ import annotations

import html
import json
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from activity_logger import EVENT_DATA_RESET, fetch_activity_logs, log_activity
from ai_assistant import AIAnalysisResult, is_api_key_configured, resolve_model_name
from crm_workflow import (
    CRMCheckReport,
    analyze_single_lead,
    run_crm_checks,
    run_deterministic_checks,
)
from db import (
    DEFAULT_CSV_PATH,
    DEFAULT_DB_PATH,
    add_lead_record,
    init_db,
    load_all_cached_ai_analyses,
    reset_leads_from_csv,
)
from followup_manager import approve_followup_date, format_date_iso, get_reference_date


load_dotenv()


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F9FAFB;
            color: #111827;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .topbar {
            padding-bottom: 1rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid #E5E7EB;
        }
        .topbar-title {
            color: #0F172A;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .topbar-meta {
            color: #6B7280;
            font-size: 0.875rem;
            margin-top: 0.25rem;
        }
        .metric-box {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
        }
        .metric-label {
            color: #6B7280;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .metric-value {
            color: #0F172A;
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0.2rem 0 0.15rem 0;
            line-height: 1.15;
        }
        .metric-note {
            color: #6B7280;
            font-size: 0.78rem;
        }
        .queue-bar {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-top: 0.85rem;
            margin-bottom: 0.5rem;
            font-size: 0.88rem;
            color: #374151;
        }
        .card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .tag {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .tag-high { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
        .tag-medium { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
        .tag-low { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
        .tag-dup { background: #FFF7ED; color: #9A3412; border: 1px solid #FED7AA; }
        .tag-overdue { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
        .tag-missing { background: #F3F4F6; color: #374151; border: 1px solid #D1D5DB; }
        .tag-ok { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _priority_tag(priority: str) -> str:
    cls = {
        "High": "tag-high",
        "Medium": "tag-medium",
        "Low": "tag-low",
    }.get(priority, "tag-low")
    return f'<span class="tag {cls}">{html.escape(priority)} Priority</span>'


def _render_overview(report: CRMCheckReport) -> None:
    cols = st.columns(5)
    cards = [
        ("Total Leads", report.total_leads, "In CRM database"),
        ("High Priority", report.high_priority_count, "Immediate follow-up"),
        ("Overdue", report.overdue_count, f"Due before {report.reference_date.isoformat()}"),
        ("Missing Follow-up", report.missing_followup_count, "No date scheduled"),
        ("Duplicate Records", report.duplicate_record_count, "Manual review needed"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-label">{html.escape(label)}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-note">{html.escape(note)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    overdue_ids = [r.lead_id for r in report.followups.values() if r.status == "Overdue"]
    missing_ids = [r.lead_id for r in report.followups.values() if r.status == "Missing"]
    dup_groups = [" / ".join(g.lead_ids) for g in report.duplicate_groups]

    items: list[str] = []
    if overdue_ids:
        items.append(f"<strong>Overdue:</strong> {', '.join(overdue_ids)}")
    if dup_groups:
        items.append(f"<strong>Duplicates:</strong> {', '.join(dup_groups)}")
    if missing_ids:
        items.append(f"<strong>Missing Dates:</strong> {', '.join(missing_ids)}")

    summary_text = (
        " &nbsp;&nbsp;|&nbsp;&nbsp; ".join(items)
        if items
        else "All leads have scheduled follow-ups and no duplicate conflicts remain."
    )
    st.markdown(
        f'<div class="queue-bar"><strong>Pending Review:</strong> &nbsp;{summary_text}</div>',
        unsafe_allow_html=True,
    )


def _render_lead_management(report: CRMCheckReport) -> None:
    st.subheader("Lead Management")
    f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
    with f_col1:
        search_query = st.text_input(
            "Search by name or company",
            placeholder="Search Kabir, BrightPath, PixelNest...",
            key="lead_search",
        ).strip().lower()
    with f_col2:
        priority_filter = st.selectbox(
            "Filter by Priority",
            ["All", "High", "Medium", "Low"],
            key="priority_filter",
        )
    with f_col3:
        statuses = sorted({str(lead.get("status", "")) for lead in report.leads if lead.get("status")})
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", *statuses],
            key="status_filter",
        )

    rows: list[dict[str, Any]] = []
    for lead in report.leads:
        lid = str(lead["lead_id"])
        p = report.priorities[lid]
        dup = report.duplicate_flags[lid]
        fu = report.followups[lid]

        if search_query:
            haystack = f"{lead.get('name', '')} {lead.get('company', '')} {lid}".lower()
            if search_query not in haystack:
                continue
        if priority_filter != "All" and p.priority != priority_filter:
            continue
        if status_filter != "All" and str(lead.get("status", "")) != status_filter:
            continue

        rows.append(
            {
                "ID": lid,
                "Name": lead["name"],
                "Company": lead["company"],
                "Status": lead["status"],
                "Priority": p.priority,
                "Attention Level": p.recommended_attention_level,
                "Priority Reason": p.reason,
                "Follow-up Status": fu.status,
                "Next Follow-up": format_date_iso(fu.current_followup),
                "Duplicate Check": (
                    f"Duplicate ({', '.join(dup.matching_lead_ids)})" if dup.is_duplicate else "Clear"
                ),
                "Last Contact": lead.get("last_contact") or "Not set",
                "Notes": lead.get("notes", ""),
            }
        )

    if not rows:
        st.info("No leads match the current search or filter criteria.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "Priority Reason": st.column_config.TextColumn(width="large"),
            "Notes": st.column_config.TextColumn(width="large"),
        },
    )


def _render_duplicate_detection(report: CRMCheckReport) -> None:
    st.subheader("Duplicate Detection")
    st.caption(
        "Leads matching on normalized email or phone number are listed side by side for manual review. "
        "No records are merged or deleted automatically."
    )

    if not report.duplicate_groups:
        st.success("No duplicate customer records detected.")
        return

    leads_by_id = {str(lead["lead_id"]): lead for lead in report.leads}

    for group in report.duplicate_groups:
        st.warning(f"**{group.group_id} ({group.review_status}):** {group.explanation}")
        cols = st.columns(len(group.lead_ids))
        for col, lid in zip(cols, group.lead_ids):
            lead = leads_by_id[lid]
            fu = report.followups[lid]
            p = report.priorities[lid]
            with col:
                st.markdown(
                    f"""
                    <div class="card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
                            <strong>{html.escape(lid)} - {html.escape(lead['name'])}</strong>
                            <span class="tag tag-dup">{html.escape(group.review_status)}</span>
                        </div>
                        <p style="margin:0.2rem 0;"><strong>Company:</strong> {html.escape(lead['company'])}</p>
                        <p style="margin:0.2rem 0;"><strong>Status:</strong> {html.escape(lead['status'])} &nbsp; {_priority_tag(p.priority)}</p>
                        <p style="margin:0.2rem 0;"><strong>Email:</strong> {html.escape(lead.get('email') or 'Not provided')}</p>
                        <p style="margin:0.2rem 0;"><strong>Phone:</strong> {html.escape(lead.get('phone') or 'Not provided')}</p>
                        <p style="margin:0.2rem 0;"><strong>Last Contact:</strong> {html.escape(lead.get('last_contact') or 'Not set')}</p>
                        <p style="margin:0.2rem 0;"><strong>Next Follow-up:</strong> {html.escape(format_date_iso(fu.current_followup))}</p>
                        <p style="margin:0.55rem 0 0 0; color:#374151;"><strong>Notes:</strong> {html.escape(lead.get('notes', ''))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_followup_item(lead: dict[str, Any], rec: Any, priority_label: str) -> None:
    lid = rec.lead_id
    tag_cls = "tag-overdue" if rec.status == "Overdue" else "tag-missing"
    status_text = (
        f"Overdue by {rec.days_overdue}d" if rec.status == "Overdue" else "Missing Follow-up"
    )

    with st.container(border=True):
        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.markdown(
                f"**{lid} - {rec.lead_name}** ({rec.company}) &nbsp; "
                f'<span class="tag {tag_cls}">{html.escape(status_text)}</span> '
                f"&nbsp; {_priority_tag(priority_label)}",
                unsafe_allow_html=True,
            )
            st.write(f"**Current Follow-up:** `{format_date_iso(rec.current_followup)}`")
            st.write(f"**Suggested Action:** {rec.suggested_action}")
            st.caption(f"Note: {lead.get('notes', '')}")

        with top_r:
            default_date = rec.suggested_date or date.today()
            chosen_date = st.date_input(
                "Approved Follow-up Date",
                value=default_date,
                key=f"fu_date_{lid}",
            )
            if st.button(
                f"Approve ({lid})",
                key=f"approve_btn_{lid}",
                type="primary",
                width="stretch",
            ):
                prev_val, new_val = approve_followup_date(
                    lead_id=lid,
                    approved_date=chosen_date,
                    db_path=DEFAULT_DB_PATH,
                    reason=rec.suggested_action,
                )
                st.session_state["approval_notice"] = (
                    f"Updated {lid} ({rec.lead_name}): {prev_val} -> {new_val}."
                )
                st.session_state.pop("last_report", None)
                st.rerun()


def _render_followup_management(report: CRMCheckReport) -> None:
    st.subheader("Follow-up Management")
    st.caption(
        f"Reference date: {report.reference_date.isoformat()}. "
        "Existing follow-up dates are preserved until a salesperson approves a change."
    )

    if notice := st.session_state.pop("approval_notice", None):
        st.success(notice)

    leads_by_id = {str(lead["lead_id"]): lead for lead in report.leads}
    overdue = [rec for rec in report.followups.values() if rec.status == "Overdue"]
    missing = [rec for rec in report.followups.values() if rec.status == "Missing"]
    scheduled = [rec for rec in report.followups.values() if rec.status == "Scheduled"]

    st.markdown("**Overdue Follow-ups**")
    if not overdue:
        st.info("No overdue follow-ups.")
    else:
        for rec in overdue:
            _render_followup_item(leads_by_id[rec.lead_id], rec, report.priorities[rec.lead_id].priority)

    st.markdown("**Leads Without Follow-up Dates**")
    if not missing:
        st.info("All leads have a follow-up date scheduled.")
    else:
        for rec in missing:
            _render_followup_item(leads_by_id[rec.lead_id], rec, report.priorities[rec.lead_id].priority)

    if scheduled:
        st.markdown("**Upcoming Scheduled Follow-ups**")
        sched_rows = [
            {
                "ID": rec.lead_id,
                "Name": rec.lead_name,
                "Company": rec.company,
                "Scheduled Follow-up": format_date_iso(rec.current_followup),
                "Status": rec.suggested_action,
            }
            for rec in scheduled
        ]
        st.dataframe(pd.DataFrame(sched_rows), width="stretch", hide_index=True)


def _render_ai_result_card(lead: dict[str, Any], result: AIAnalysisResult, show_json: bool = False) -> None:
    lid = str(lead["lead_id"])
    if not result.success:
        st.error(f"**{lid} ({lead['name']}) - AI Unavailable:** {result.error_message}")
        return

    cache_label = "Cached" if result.from_cache else f"Gemini ({result.model_name})"
    st.markdown(
        f"""
        <div class="card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                <strong>{html.escape(lid)} - {html.escape(lead['name'])} ({html.escape(lead['company'])})</strong>
                <span>{_priority_tag(result.buying_intent)} &nbsp; <span class="tag tag-ok">{html.escape(cache_label)}</span></span>
            </div>
            <p style="margin:0.25rem 0 0.45rem 0; font-size:0.85rem; color:#6B7280;"><strong>Customer Note:</strong> {html.escape(lead.get('notes', ''))}</p>
            <p style="margin:0.3rem 0;"><strong>Summary:</strong> {html.escape(result.summary)}</p>
            <p style="margin:0.3rem 0;"><strong>Suggested Next Action:</strong> {html.escape(result.suggested_next_action)}</p>
            <p style="margin:0.3rem 0; color:#4B5563;"><strong>Reason:</strong> {html.escape(result.reason)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if show_json:
        with st.expander(f"Structured JSON ({lid})"):
            st.code(
                json.dumps(
                    {
                        "summary": result.summary,
                        "buying_intent": result.buying_intent,
                        "suggested_next_action": result.suggested_next_action,
                        "reason": result.reason,
                    },
                    indent=2,
                ),
                language="json",
            )


def _render_ai_assistant(report: CRMCheckReport, cached_ai: dict[str, AIAnalysisResult]) -> None:
    st.subheader("AI Lead Assistant")
    model_name = resolve_model_name()
    if is_api_key_configured():
        st.caption(f"Model: {model_name}. Successful analyses are cached in SQLite by note hash.")
    else:
        st.warning(
            "GEMINI_API_KEY is not configured in .env. Deterministic CRM checks continue to work normally; "
            "add a valid key in .env to enable AI lead analysis."
        )

    lead_options = {
        f"{lead['lead_id']} - {lead['name']} ({lead['company']})": lead for lead in report.leads
    }
    sel_col, btn_col1, btn_col2 = st.columns([3, 1, 1])
    with sel_col:
        selected_label = st.selectbox("Select a lead", list(lead_options.keys()), key="ai_lead_select")
    selected_lead = lead_options[selected_label]
    selected_id = str(selected_lead["lead_id"])

    with btn_col1:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button("Analyze Lead", type="primary", width="stretch")
    with btn_col2:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        refresh_clicked = st.button("Refresh AI", width="stretch")

    if analyze_clicked or refresh_clicked:
        with st.spinner(f"Analyzing {selected_id}..."):
            ai_result = analyze_single_lead(
                selected_lead,
                db_path=DEFAULT_DB_PATH,
                force_refresh=refresh_clicked,
            )
        st.session_state.setdefault("ai_latest", {})[selected_id] = ai_result

    combined_ai: dict[str, AIAnalysisResult] = {}
    combined_ai.update(cached_ai)
    combined_ai.update(report.ai_results)
    combined_ai.update(st.session_state.get("ai_latest", {}))

    if selected_id in combined_ai:
        st.markdown("**Selected Lead Analysis**")
        _render_ai_result_card(selected_lead, combined_ai[selected_id], show_json=True)
    else:
        st.info("Click Analyze Lead above or Run CRM Checks to generate AI insights.")

    other_results = [
        (lead, combined_ai[str(lead["lead_id"])])
        for lead in report.leads
        if str(lead["lead_id"]) in combined_ai and str(lead["lead_id"]) != selected_id
    ]
    if other_results:
        st.markdown("**Other Analyzed Leads**")
        for lead, res in other_results:
            _render_ai_result_card(lead, res)


def _render_activity_log() -> None:
    st.subheader("Activity Log")
    event_types = [
        "All",
        "CRM_CHECK_RUN",
        "DUPLICATE_DETECTED",
        "OVERDUE_DETECTED",
        "AI_ANALYSIS",
        "FOLLOWUP_APPROVED",
        "DATA_RESET",
    ]
    selected_event = st.selectbox("Filter by Event Type", event_types, key="log_filter")
    logs = fetch_activity_logs(db_path=DEFAULT_DB_PATH, event_type=selected_event, limit=200)

    if not logs:
        st.info("No activity logs recorded yet. Click Run CRM Checks to create the first entry.")
        return

    df_logs = pd.DataFrame(logs)[["id", "timestamp", "event_type", "lead_id", "summary", "details"]]
    df_logs.columns = ["ID", "Timestamp", "Event Type", "Lead ID", "Summary", "Details"]
    st.dataframe(
        df_logs,
        width="stretch",
        hide_index=True,
        column_config={
            "Summary": st.column_config.TextColumn(width="large"),
            "Details": st.column_config.TextColumn(width="medium"),
        },
    )


def main() -> None:
    st.set_page_config(
        page_title="CRM Workflow Automation",
        layout="wide",
    )
    _inject_styles()
    init_db(db_path=DEFAULT_DB_PATH, csv_path=DEFAULT_CSV_PATH)

    with st.sidebar:
        st.header("Settings")
        default_ref = get_reference_date()
        ref_date_input = st.date_input(
            "Reference Date",
            value=default_ref,
            help="Defaults to 2026-12-04 for reproducible assignment checks.",
        )
        force_ai_refresh = st.checkbox(
            "Bypass AI cache on Run CRM Checks",
            value=False,
        )
        st.divider()
        api_ready = is_api_key_configured()
        st.write(f"**Gemini API:** {'Connected' if api_ready else 'Not configured'}")
        st.write(f"**Model:** `{resolve_model_name()}`")
        st.divider()
        if st.button("Reset Sample Data", width="stretch"):
            count = reset_leads_from_csv(db_path=DEFAULT_DB_PATH, csv_path=DEFAULT_CSV_PATH)
            log_activity(
                event_type=EVENT_DATA_RESET,
                summary=f"Reset CRM leads table to sample dataset ({count} records).",
                db_path=DEFAULT_DB_PATH,
            )
            st.session_state.pop("last_report", None)
            st.session_state.pop("ai_latest", None)
            st.session_state["checks_has_run"] = False
            st.session_state["seen_lead_ids"] = set()
            st.rerun()

        st.divider()
        with st.expander("Add New Lead"):
            with st.form("add_lead_form", clear_on_submit=True):
                new_name = st.text_input("Name")
                new_company = st.text_input("Company")
                new_status = st.selectbox("Status", ["New", "Contacted", "Qualified"])
                new_notes = st.text_area("Customer Note", height=80)
                new_email = st.text_input("Email (optional)")
                new_phone = st.text_input("Phone (optional)")
                add_submitted = st.form_submit_button("Save Lead", width="stretch")
                if add_submitted:
                    if not new_name.strip() or not new_company.strip() or not new_notes.strip():
                        st.error("Name, Company, and Customer Note are required.")
                    else:
                        created_id = add_lead_record(
                            name=new_name,
                            company=new_company,
                            status=new_status,
                            notes=new_notes,
                            email=new_email,
                            phone=new_phone,
                            last_contact=ref_date_input.isoformat(),
                            db_path=DEFAULT_DB_PATH,
                        )
                        st.success(f"Saved {created_id}. Click Run CRM Checks to include it.")

    api_status = "Gemini Connected" if api_ready else "Gemini Offline (Rule Checks Active)"
    title_col, btn_col = st.columns([3.8, 1.2])
    with title_col:
        st.markdown(
            f"""
            <div class="topbar">
                <h1 class="topbar-title">CRM Workflow Automation</h1>
                <div class="topbar-meta">
                    Reference Date: {html.escape(ref_date_input.isoformat())} &nbsp;&middot;&nbsp;
                    Model: {html.escape(resolve_model_name())} &nbsp;&middot;&nbsp;
                    {html.escape(api_status)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run CRM Checks",
            type="primary",
            width="stretch",
        )

    if run_clicked:
        with st.spinner("Running CRM checks..."):
            report = run_crm_checks(
                db_path=DEFAULT_DB_PATH,
                csv_path=DEFAULT_CSV_PATH,
                reference_date=ref_date_input,
                run_ai=True,
                force_refresh_ai=force_ai_refresh,
            )
        prev_seen: set[str] = st.session_state.get("seen_lead_ids", set())
        current_ids = [str(lead["lead_id"]) for lead in report.leads]
        newly_added = [lid for lid in current_ids if lid not in prev_seen]
        first_run = not st.session_state.get("checks_has_run", False)

        st.session_state["checks_has_run"] = True
        st.session_state["seen_lead_ids"] = set(current_ids)
        st.session_state["last_report"] = report
        st.session_state["last_ref_date"] = ref_date_input

        if first_run:
            status_msg = f"Initial check complete: loaded {len(current_ids)} lead(s)."
        elif newly_added:
            status_msg = (
                f"CRM checks updated: added {len(newly_added)} new lead(s) ({', '.join(newly_added)}). "
                "Existing records preserved."
            )
        else:
            status_msg = (
                f"CRM checks refreshed: no new leads found. Existing {len(current_ids)} lead(s) are up to date."
            )

        if report.ai_errors:
            sample_err = next(iter(report.ai_errors.values()))
            st.warning(f"{status_msg} AI notice: {sample_err}")
        else:
            st.success(status_msg)
    elif st.session_state.get("checks_has_run", False):
        report = run_deterministic_checks(
            db_path=DEFAULT_DB_PATH,
            csv_path=DEFAULT_CSV_PATH,
            reference_date=ref_date_input,
        )
        prior_report: CRMCheckReport | None = st.session_state.get("last_report")
        if prior_report and st.session_state.get("last_ref_date") == ref_date_input:
            report.ai_results = prior_report.ai_results
            report.ai_errors = prior_report.ai_errors
    else:
        st.markdown(
            """
            <div class="card" style="padding: 2rem 1.5rem; text-align: center; margin-top: 0.75rem;">
                <h3 style="margin: 0 0 0.5rem 0; color: #0F172A;">Ready to Run CRM Checks</h3>
                <p style="margin: 0; color: #4B5563; max-width: 640px; margin-left: auto; margin-right: auto;">
                    No CRM results are loaded yet. Click <strong>Run CRM Checks</strong> to load lead records,
                    evaluate lead priorities, detect duplicates, flag overdue or missing follow-ups, and run AI note analysis.
                    Subsequent runs only add newly entered leads while preserving approved updates.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    cached_ai = load_all_cached_ai_analyses(db_path=DEFAULT_DB_PATH)

    _render_overview(report)
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    tab_leads, tab_dups, tab_followups, tab_ai, tab_logs = st.tabs(
        [
            f"Lead Management ({report.total_leads})",
            f"Duplicate Detection ({report.duplicate_record_count})",
            f"Follow-up Management ({report.overdue_count + report.missing_followup_count})",
            "AI Lead Assistant",
            "Activity Log",
        ]
    )

    with tab_leads:
        _render_lead_management(report)
    with tab_dups:
        _render_duplicate_detection(report)
    with tab_followups:
        _render_followup_management(report)
    with tab_ai:
        _render_ai_assistant(report, cached_ai)
    with tab_logs:
        _render_activity_log()


if __name__ == "__main__":
    main()
