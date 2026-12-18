"""Academic Performance & Progress Analytics Service."""


def compute_grade(total_marks: int) -> tuple[str, float]:
    """Return letter grade and 10-point grade point for marks out of 100."""
    if total_marks >= 90:
        return "O", 10.0
    if total_marks >= 80:
        return "A+", 9.0
    if total_marks >= 70:
        return "A", 8.0
    if total_marks >= 60:
        return "B+", 7.0
    if total_marks >= 50:
        return "B", 6.0
    if total_marks >= 40:
        return "C", 5.0
    return "F", 0.0


def enrich_subjects(subject_rows: list[dict]) -> dict:
    """Enrich DB subject rows with totals, grades, gaps, and aggregate academic stats."""
    enriched = []
    graded_totals = []
    weighted_gp_sum = 0.0
    total_credits = 0
    completed_count = 0
    weak_subjects = []
    strong_subjects = []

    for row in subject_rows:
        item = dict(row)
        ext = item.get("external_marks")
        int_m = item.get("internal_marks")
        credits = int(item.get("credits") or 4)
        target = int(item.get("target_marks") or 75)

        if item.get("status") == "Completed":
            completed_count += 1

        if ext is not None and int_m is not None:
            total = int(ext) + int(int_m)
            grade, gp = compute_grade(total)
            passed = total >= 40 and int(ext) >= 28
            item["total_marks"] = total
            item["grade"] = grade
            item["grade_point"] = gp
            item["passed"] = passed
            item["target_gap"] = total - target
            graded_totals.append(total)
            weighted_gp_sum += gp * credits
            total_credits += credits

            if total < 60 or not passed:
                item["performance_band"] = "Needs Focus"
                weak_subjects.append(item)
            elif total >= 80:
                item["performance_band"] = "Strong"
                strong_subjects.append(item)
            else:
                item["performance_band"] = "On Track"
        else:
            item["total_marks"] = None
            item["grade"] = "—"
            item["grade_point"] = None
            item["passed"] = None
            item["target_gap"] = None
            item["performance_band"] = "Unscored"

        enriched.append(item)

    overall_avg = round(sum(graded_totals) / len(graded_totals), 1) if graded_totals else 0.0
    gpa = round(weighted_gp_sum / total_credits, 2) if total_credits > 0 else 0.0
    highest_subject = max((s for s in enriched if s["total_marks"] is not None), key=lambda s: s["total_marks"], default=None)
    lowest_subject = min((s for s in enriched if s["total_marks"] is not None), key=lambda s: s["total_marks"], default=None)

    return {
        "subjects": enriched,
        "total_subjects": len(enriched),
        "completed_subjects": completed_count,
        "pending_subjects": len(enriched) - completed_count,
        "completion_rate": round((completed_count / len(enriched)) * 100, 1) if enriched else 0.0,
        "graded_count": len(graded_totals),
        "overall_marks_avg": overall_avg,
        "gpa": gpa,
        "highest_subject": highest_subject,
        "lowest_subject": lowest_subject,
        "weak_subjects": weak_subjects,
        "strong_subjects": strong_subjects,
    }


def build_recommendations(
    subject_summary: dict,
    quiz_stats: dict,
    planner_stats: dict,
) -> list[dict]:
    """Generate actionable, data-driven study recommendations from actual user records."""
    recs = []

    weak = subject_summary.get("weak_subjects", [])
    if weak:
        names = ", ".join(s["subject_name"] for s in weak[:3])
        recs.append({
            "type": "warning",
            "title": "Prioritize Lower-Scoring Subjects",
            "detail": f"Your marks indicate extra attention is needed in {names}. Use the Smart Study Planner and 2/5/10-Mark Question Generator on these topics.",
        })

    pending = subject_summary.get("pending_subjects", 0)
    if pending > 0:
        recs.append({
            "type": "info",
            "title": f"{pending} Pending Subject(s) Remaining",
            "detail": "Break pending subjects into daily 50-minute blocks in your Study Planner and take a 5-question MCQ quiz after each chapter.",
        })

    avg_quiz = float(quiz_stats.get("average_score") or 0)
    quizzes_taken = int(quiz_stats.get("quizzes_attempted") or 0)
    if quizzes_taken == 0:
        recs.append({
            "type": "tip",
            "title": "Start Active Recall with AI Quizzes",
            "detail": "You haven't attempted an AI MCQ quiz yet. Paste a paragraph from your notes in AI Quiz Generator to benchmark your understanding.",
        })
    elif avg_quiz < 65:
        recs.append({
            "type": "warning",
            "title": f"Boost Quiz Accuracy ({round(avg_quiz, 1)}% avg)",
            "detail": "Analyze difficult paragraphs using the Paragraph Analyzer first to clarify definitions before re-attempting MCQs.",
        })
    elif avg_quiz >= 80:
        recs.append({
            "type": "success",
            "title": f"Strong Quiz Mastery ({round(avg_quiz, 1)}% avg)",
            "detail": "Try switching AI Quiz difficulty to Hard or practicing 10-mark essay questions to deepen exam readiness.",
        })

    total_sessions = int(planner_stats.get("total_sessions") or 0)
    completed_sessions = int(planner_stats.get("completed_sessions") or 0)
    if total_sessions > 0 and completed_sessions < total_sessions:
        pct = round((completed_sessions / total_sessions) * 100)
        recs.append({
            "type": "info",
            "title": f"Study Plan Adherence: {pct}%",
            "detail": f"You have completed {completed_sessions} of {total_sessions} scheduled study sessions. Check off sessions as you finish them.",
        })

    if not recs:
        recs.append({
            "type": "success",
            "title": "Great Momentum!",
            "detail": "Keep summarizing new chapters, analyzing key concepts, and tracking your marks consistently.",
        })

    return recs
