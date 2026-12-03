from datetime import datetime, timedelta, timezone


CAPACITY_DEFAULTS = {
    "staffed_beds": 120,
    "monthly_admissions": 420,
    "eligible_admission_percent": 18,
    "assumed_los_reduction_days": 0.5,
    "planning_horizon_days": 30,
}


def synthetic_capacity_admissions():
    now = datetime.now(timezone.utc)
    examples = [
        {
            "admission_id": "SYN-ADM-001",
            "department": "General Medicine",
            "length_of_stay_days": 4,
            "events": [
                (
                    4,
                    "Synthetic example created",
                    "Synthetic data generator",
                    "System",
                    "Created only to demonstrate the admission audit timeline; this is not a real encounter.",
                ),
                (
                    3,
                    "Risk estimate recorded",
                    "Demo clinician",
                    "Clinician",
                    "Illustrative workflow event for the synthetic example; not a clinical assessment.",
                ),
                (
                    2,
                    "Follow-up plan approved",
                    "Demo clinician",
                    "Clinician",
                    "The fictional scenario demonstrates a clinician approval before coordination.",
                ),
                (
                    1,
                    "Follow-up marked complete",
                    "Demo coordinator",
                    "Care Coordinator",
                    "The fictional follow-up was marked complete to demonstrate a recorded status change.",
                ),
            ],
        },
        {
            "admission_id": "SYN-ADM-002",
            "department": "Cardiology",
            "length_of_stay_days": 6,
            "events": [
                (
                    6,
                    "Synthetic example created",
                    "Synthetic data generator",
                    "System",
                    "Created only to demonstrate the admission audit timeline; this is not a real encounter.",
                ),
                (
                    5,
                    "Risk estimate recorded",
                    "Demo clinician",
                    "Clinician",
                    "Illustrative workflow event for the synthetic example; not a clinical assessment.",
                ),
                (
                    4,
                    "Recommendation escalated",
                    "Demo clinician",
                    "Clinician",
                    "A fictional escalation decision is shown for audit demonstration only.",
                ),
            ],
        },
        {
            "admission_id": "SYN-ADM-003",
            "department": "Respiratory Medicine",
            "length_of_stay_days": 3,
            "events": [
                (
                    3,
                    "Synthetic example created",
                    "Synthetic data generator",
                    "System",
                    "Created only to demonstrate the admission audit timeline; this is not a real encounter.",
                ),
                (
                    2,
                    "Discharge draft generated",
                    "Demo clinician",
                    "Clinician",
                    "A fictional draft-generation event is shown; no discharge decision is implied.",
                ),
                (
                    1,
                    "Discharge draft approved",
                    "Demo clinician",
                    "Clinician",
                    "A fictional approval event demonstrates who approved and why; this is not a real record.",
                ),
            ],
        },
    ]

    admissions = []
    for example in examples:
        audit_events = []
        for index, event in enumerate(example["events"], start=1):
            days_ago, action, actor_name, actor_role, reason = event
            audit_events.append({
                "id": f'{example["admission_id"]}-{index}',
                "actor_name": actor_name,
                "actor_role": actor_role,
                "action": action,
                "reason": reason,
                "occurred_at": (
                    now - timedelta(days=days_ago)
                ).isoformat(timespec="seconds"),
                "details": {},
            })
        admissions.append({
            "admission_id": example["admission_id"],
            "department": example["department"],
            "length_of_stay_days": example["length_of_stay_days"],
            "is_synthetic_demo": True,
            "audit_events": audit_events,
        })

    return admissions
