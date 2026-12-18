"""Personalized Smart Study Timetable & Planner Service."""

from datetime import date, datetime, timedelta


def _format_slot(start_hour: int, offset_hours: int, duration_minutes: int = 60) -> str:
    base = datetime(2026, 1, 1, start_hour % 24, 0) + timedelta(hours=offset_hours)
    end = base + timedelta(minutes=duration_minutes)
    return f"{base.strftime('%I:%M %p').lstrip('0')} – {end.strftime('%I:%M %p').lstrip('0')}"


def _compute_subject_weight(subject: dict, today: date) -> tuple[float, str, str]:
    """Compute scheduling weight, priority label, and recommended focus mode."""
    priority = (subject.get("priority") or "Medium").capitalize()
    priority_base = {"High": 3.0, "Medium": 2.0, "Low": 1.2}.get(priority, 2.0)

    status = subject.get("status") or "Pending"
    status_factor = 1.35 if status != "Completed" else 0.7

    ext = subject.get("external_marks")
    int_m = subject.get("internal_marks")
    marks_factor = 1.0
    focus_mode = "Concept Deep Dive & Notes"

    if ext is not None and int_m is not None:
        total = int(ext) + int(int_m)
        if total < 50:
            marks_factor = 1.6
            focus_mode = "Weak Area Reinforcement & Practice"
        elif total < 70:
            marks_factor = 1.25
            focus_mode = "Problem Solving & Past Questions"
        else:
            marks_factor = 0.9
            focus_mode = "Revision & Timed Mock Quiz"
    elif status == "Completed":
        focus_mode = "Quick Revision & Recall"

    exam_factor = 1.0
    exam_date = subject.get("exam_date")
    if exam_date:
        if isinstance(exam_date, str):
            try:
                exam_date = date.fromisoformat(exam_date)
            except ValueError:
                exam_date = None
        if isinstance(exam_date, date):
            days_left = (exam_date - today).days
            if 0 <= days_left <= 7:
                exam_factor = 1.7
                focus_mode = "Exam Sprint & Past Papers"
            elif 8 <= days_left <= 21:
                exam_factor = 1.35

    weight = round(priority_base * status_factor * marks_factor * exam_factor, 2)
    return weight, priority, focus_mode


def generate_personalized_timetable(
    subjects: list[dict],
    hours_per_day: int,
    total_days: int,
    start_date: date | None = None,
    start_hour: int = 9,
    include_revision: bool = True,
) -> list[dict]:
    """Generate a balanced, priority-weighted multi-day study timetable."""
    if not subjects:
        raise ValueError("Please provide or select at least one subject.")

    today = start_date or date.today()
    weighted = []
    for subj in subjects:
        name = (subj.get("subject_name") or "").strip()
        if not name:
            continue
        weight, priority, focus_mode = _compute_subject_weight(subj, today)
        weighted.append({
            "subject_name": name,
            "priority": priority,
            "weight": weight,
            "focus_mode": focus_mode,
            "assigned": 0,
        })

    if not weighted:
        raise ValueError("Please provide at least one valid subject name.")

    plan = []
    last_subject = None

    for day_num in range(1, total_days + 1):
        current_date = today + timedelta(days=day_num - 1)
        sessions = []

        for slot_idx in range(hours_per_day):
            # Pick subject with lowest (assigned / weight) deficit, avoiding back-to-back repeat if >1 subject
            candidates = sorted(
                weighted,
                key=lambda s: (
                    s["assigned"] / max(0.1, s["weight"]),
                    1 if (len(weighted) > 1 and s["subject_name"] == last_subject) else 0,
                    -s["weight"],
                ),
            )
            chosen = candidates[0]
            chosen["assigned"] += 1
            last_subject = chosen["subject_name"]

            # Every 4th day or final session on multi-day plans, schedule active recall/revision
            if include_revision and day_num % 4 == 0 and slot_idx == hours_per_day - 1:
                focus = f"Active Recall & Quiz ({chosen['subject_name']})"
            elif chosen["assigned"] % 3 == 0:
                focus = "Practice Questions & Flashcards"
            else:
                focus = chosen["focus_mode"]

            sessions.append({
                "time_slot": _format_slot(start_hour, slot_idx, 50),
                "subject_name": chosen["subject_name"],
                "focus_topic": focus,
                "priority": chosen["priority"],
                "duration_minutes": 50,
            })

        plan.append({
            "day": day_num,
            "date": current_date.isoformat(),
            "date_label": current_date.strftime("%a, %b %d"),
            "sessions": sessions,
        })

    return plan
