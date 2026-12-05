"""Duplicate customer record detector.

Normalizes email addresses and phone numbers to flag potential duplicate leads
for manual human review. Never deletes or merges records automatically.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class DuplicateGroup:
    """Represents a cluster of leads flagged as potential duplicates."""

    group_id: str
    lead_ids: tuple[str, ...]
    matched_fields: tuple[str, ...]
    normalized_email: str
    normalized_phone: str
    explanation: str
    review_status: str = "Pending Manual Review"


@dataclass(frozen=True)
class LeadDuplicateFlag:
    """Per-lead duplicate flag referencing matching lead IDs and explanation."""

    lead_id: str
    is_duplicate: bool
    matching_lead_ids: tuple[str, ...]
    explanation: str
    review_status: str = "Pending Manual Review"


def normalize_email(email: str | None) -> str:
    """Normalize an email address by lowercasing and removing all whitespace."""
    if not email:
        return ""
    return re.sub(r"\s+", "", str(email)).lower()


def normalize_phone(phone: str | None) -> str:
    """Normalize a phone number by stripping spaces and punctuation while keeping digits."""
    if not phone:
        return ""
    return re.sub(r"\D", "", str(phone))


def detect_duplicates(
    leads: list[Mapping[str, Any]],
) -> tuple[list[DuplicateGroup], dict[str, LeadDuplicateFlag]]:
    """Detect potential duplicate leads based on normalized email or phone.

    Args:
        leads: Sequence of lead record mappings.

    Returns:
        A tuple of:
        - ``groups``: List of ``DuplicateGroup`` clusters (each with >= 2 leads).
        - ``flags_by_lead``: Mapping of ``lead_id`` -> ``LeadDuplicateFlag``.
    """
    email_index: dict[str, list[str]] = defaultdict(list)
    phone_index: dict[str, list[str]] = defaultdict(list)
    lead_order: list[str] = []
    normalized_contacts: dict[str, tuple[str, str]] = {}

    for lead in leads:
        lead_id = str(lead.get("lead_id", "")).strip()
        if not lead_id:
            continue
        lead_order.append(lead_id)
        norm_email = normalize_email(lead.get("email"))
        norm_phone = normalize_phone(lead.get("phone"))
        normalized_contacts[lead_id] = (norm_email, norm_phone)

        if norm_email:
            email_index[norm_email].append(lead_id)
        if norm_phone:
            phone_index[norm_phone].append(lead_id)

    adjacency: dict[str, set[str]] = {lid: set() for lid in lead_order}
    match_reasons: dict[tuple[str, str], set[str]] = defaultdict(set)

    for norm_email, matched_ids in email_index.items():
        if len(matched_ids) > 1:
            for i, lid_a in enumerate(matched_ids):
                for lid_b in matched_ids[i + 1 :]:
                    adjacency[lid_a].add(lid_b)
                    adjacency[lid_b].add(lid_a)
                    match_reasons[(lid_a, lid_b)].add(f"email ({norm_email})")
                    match_reasons[(lid_b, lid_a)].add(f"email ({norm_email})")

    for norm_phone, matched_ids in phone_index.items():
        if len(matched_ids) > 1:
            for i, lid_a in enumerate(matched_ids):
                for lid_b in matched_ids[i + 1 :]:
                    adjacency[lid_a].add(lid_b)
                    adjacency[lid_b].add(lid_a)
                    match_reasons[(lid_a, lid_b)].add(f"phone ({norm_phone})")
                    match_reasons[(lid_b, lid_a)].add(f"phone ({norm_phone})")

    visited: set[str] = set()
    groups: list[DuplicateGroup] = []
    flags_by_lead: dict[str, LeadDuplicateFlag] = {}
    order_pos = {lid: idx for idx, lid in enumerate(lead_order)}

    group_counter = 1
    for lid in lead_order:
        if lid in visited or not adjacency[lid]:
            continue

        component: list[str] = []
        queue = [lid]
        visited.add(lid)
        while queue:
            current = queue.pop(0)
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        component.sort(key=lambda item: order_pos[item])

        matched_field_labels: set[str] = set()
        shared_emails: set[str] = set()
        shared_phones: set[str] = set()
        for i, a in enumerate(component):
            for b in component[i + 1 :]:
                for reason in match_reasons.get((a, b), set()):
                    if reason.startswith("email"):
                        matched_field_labels.add("email")
                        shared_emails.add(normalized_contacts[a][0])
                    elif reason.startswith("phone"):
                        matched_field_labels.add("phone")
                        shared_phones.add(normalized_contacts[a][1])

        reason_parts: list[str] = []
        if "email" in matched_field_labels:
            reason_parts.append(f"matching normalized email ({', '.join(sorted(shared_emails))})")
        if "phone" in matched_field_labels:
            reason_parts.append(f"matching normalized phone ({', '.join(sorted(shared_phones))})")

        explanation = (
            f"Leads {', '.join(component)} share "
            + " and ".join(reason_parts)
            + ". Flagged for manual review; records preserved without merging."
        )

        groups.append(
            DuplicateGroup(
                group_id=f"DUP-{group_counter}",
                lead_ids=tuple(component),
                matched_fields=tuple(sorted(matched_field_labels)),
                normalized_email=", ".join(sorted(shared_emails)),
                normalized_phone=", ".join(sorted(shared_phones)),
                explanation=explanation,
            )
        )
        group_counter += 1

        for member_id in component:
            others = tuple(other for other in component if other != member_id)
            flags_by_lead[member_id] = LeadDuplicateFlag(
                lead_id=member_id,
                is_duplicate=True,
                matching_lead_ids=others,
                explanation=explanation,
            )

    for lid in lead_order:
        if lid not in flags_by_lead:
            flags_by_lead[lid] = LeadDuplicateFlag(
                lead_id=lid,
                is_duplicate=False,
                matching_lead_ids=(),
                explanation="No duplicate contact records detected.",
                review_status="Clear",
            )

    return groups, flags_by_lead
