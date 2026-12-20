"""AI Smart Study Assistant - Upgraded Flask Application."""

from datetime import date, datetime
from functools import wraps
import hmac
import json
import os
import random
import re
import secrets
import time
from flask import g

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

from db.connection import db_cursor, get_db_connection
from db.migrations import run_safe_migrations
from services.ai_engine import (
    analyze_paragraph,
    generate_important_questions,
    generate_mcq_quiz,
    summarize_notes,
)
from services.analytics_service import build_recommendations, enrich_subjects
from services.file_extractor import resolve_study_text
from services.planner_service import generate_personalized_timetable

load_dotenv()

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

@app.before_request
def start_request_timer():
    g.request_start_time = time.perf_counter()


@app.after_request
def log_request_timer(response):
    start = getattr(g, "request_start_time", None)

    if start is not None:
        duration = time.perf_counter() - start

        print(
            f"REQUEST TIMING: {request.method} {request.path} "
            f"| {duration:.3f} seconds "
            f"| HTTP {response.status_code}",
            flush=True
        )

    return response

APP_ENV = os.getenv("APP_ENV", "development").lower()
SECRET_KEY = os.getenv("SECRET_KEY")

if APP_ENV == "production" and not SECRET_KEY:
    raise RuntimeError("Set SECRET_KEY in the hosting environment.")

app.secret_key = SECRET_KEY or "local-development-key-change-before-deployment"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = APP_ENV == "production"

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


# ---------- STARTUP MIGRATIONS & SECURITY ----------

def _ensure_migrations():
    try:
        run_safe_migrations()
    except Exception as exc:
        app.logger.warning("Migration check deferred: %s", exc)


@app.before_request
def before_request_checks():
    _ensure_migrations()

    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        session_token = session.get("_csrf_token")
        submitted_token = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
        if not session_token or not submitted_token or not hmac.compare_digest(str(session_token), str(submitted_token)):
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"ok": False, "error": "Invalid or expired security token. Please refresh."}), 400
            flash("Your form session expired. Please try submitting again.", "error")
            return redirect(request.referrer or url_for("home"))


def get_csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.context_processor
def inject_globals():
    return {
        "csrf_token": get_csrf_token,
        "student_name": session.get("student_name", "Student"),
        "current_year": datetime.now().year,
        "active_endpoint": request.endpoint or "",
    }


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    flash("Uploaded file is too large. Maximum allowed size is 10 MB.", "error")
    return redirect(request.referrer or url_for("home"))


@app.errorhandler(404)
def handle_404(_error):
    return render_template("error.html", code=404, title="Page Not Found", message="The page you requested could not be found."), 404


@app.errorhandler(500)
def handle_500(_error):
    return render_template("error.html", code=500, title="Server Error", message="Something went wrong while processing your request."), 500


# ---------- AUTH DECORATOR & HELPERS ----------

def login_required(route_function):
    @wraps(route_function)
    def wrapper(*args, **kwargs):
        if "student_id" not in session:
            return redirect(url_for("login"))
        return route_function(*args, **kwargs)
    return wrapper


def _safe_error_message(exc: Exception, fallback: str = "An unexpected error occurred.") -> str:
    app.logger.exception("%s: %s", fallback, exc)
    if APP_ENV == "production":
        return fallback
    return f"{fallback} ({exc})"


def _get_student_subjects(student_id: int) -> list[dict]:
    with db_cursor(dictionary=True) as (cursor, _):
        cursor.execute(
            """
            SELECT subject_id, subject_name, subject_code, credits, target_marks,
                   priority, exam_date, status, external_marks, internal_marks, created_at
            FROM subjects
            WHERE student_id = %s
            ORDER BY created_at DESC
            """,
            (student_id,),
        )
        return cursor.fetchall()


def _save_material_history(student_id: int, tool_type: str, title: str, source_text: str, result_obj: dict, subject_id=None):
    excerpt = (source_text or "")[:600]
    with db_cursor(commit=True) as (cursor, _):
        cursor.execute(
            """
            INSERT INTO study_materials_history
            (student_id, subject_id, tool_type, title, source_excerpt, result_json)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                student_id,
                subject_id or None,
                tool_type,
                title[:200],
                excerpt,
                json.dumps(result_obj),
            ),
        )


def _get_material_history(student_id: int, tool_type: str | None = None, limit: int = 8) -> list[dict]:
    with db_cursor(dictionary=True) as (cursor, _):
        if tool_type:
            cursor.execute(
                """
                SELECT m.material_id, m.tool_type, m.title, m.source_excerpt, m.result_json, m.created_at,
                       s.subject_name
                FROM study_materials_history m
                LEFT JOIN subjects s ON m.subject_id = s.subject_id
                WHERE m.student_id = %s AND m.tool_type = %s
                ORDER BY m.created_at DESC
                LIMIT %s
                """,
                (student_id, tool_type, limit),
            )
        else:
            cursor.execute(
                """
                SELECT m.material_id, m.tool_type, m.title, m.source_excerpt, m.result_json, m.created_at,
                       s.subject_name
                FROM study_materials_history m
                LEFT JOIN subjects s ON m.subject_id = s.subject_id
                WHERE m.student_id = %s
                ORDER BY m.created_at DESC
                LIMIT %s
                """,
                (student_id, limit),
            )
        rows = cursor.fetchall()
        for row in rows:
            try:
                row["parsed"] = json.loads(row["result_json"])
            except Exception:
                row["parsed"] = {}
        return rows


def _parse_optional_int(value: str | None) -> int | None:
    val = (value or "").strip()
    if not val:
        return None
    return int(val)


# ---------- HEALTH CHECK (RENDER) ----------

@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


# ---------- WORKSPACE TEXT TRANSFER ----------

@app.route("/workspace/send", methods=["POST"])
@login_required
def workspace_transfer():
    target = request.form.get("target", "analyzer")
    notes = request.form.get("notes", "").strip()
    if notes:
        session["transfer_notes"] = notes[:30000]
    route_map = {
        "summarizer": "summarizer",
        "analyzer": "analyzer",
        "question_generator": "question_generator",
        "quiz": "quiz",
    }
    return redirect(url_for(route_map.get(target, "analyzer")))


# ---------- HOME DASHBOARD ----------


@app.route("/")
@login_required
def home():
    student_id = session["student_id"]
    total_start = time.perf_counter()

    try:
        part_start = time.perf_counter()
        subject_rows = _get_student_subjects(student_id)
        subject_summary = enrich_subjects(subject_rows)
        print(f"HOME TIMING: subjects = {time.perf_counter() - part_start:.3f}s", flush=True)

        with db_cursor(dictionary=True) as (cursor, _):
            part_start = time.perf_counter()
            cursor.execute("""
                SELECT COUNT(*) AS quizzes_attempted,
                       COALESCE(AVG(score_percentage), 0) AS average_score,
                       COALESCE(MAX(score_percentage), 0) AS highest_score
                FROM quiz_results
                WHERE student_id = %s
            """, (student_id,))
            quiz_stats = cursor.fetchone()
            print(f"HOME TIMING: quiz stats = {time.perf_counter() - part_start:.3f}s", flush=True)

            part_start = time.perf_counter()
            cursor.execute("""
                SELECT result_id, quiz_name, total_questions,
                       correct_answers, score_percentage, attempted_at
                FROM quiz_results
                WHERE student_id = %s
                ORDER BY attempted_at DESC
                LIMIT 4
            """, (student_id,))
            recent_quizzes = cursor.fetchall()
            print(f"HOME TIMING: recent quizzes = {time.perf_counter() - part_start:.3f}s", flush=True)

            part_start = time.perf_counter()
            cursor.execute("""
                SELECT COUNT(*) AS total_sessions,
                       COALESCE(SUM(is_completed = 1), 0) AS completed_sessions
                FROM study_plan_sessions
                WHERE student_id = %s
            """, (student_id,))
            planner_stats = cursor.fetchone()
            print(f"HOME TIMING: planner stats = {time.perf_counter() - part_start:.3f}s", flush=True)

            part_start = time.perf_counter()
            cursor.execute("""
                SELECT sp.session_id, sp.time_slot, sp.subject_name,
                       sp.focus_topic, sp.priority, sp.is_completed,
                       sp.session_date, sp.day_number
                FROM study_plan_sessions sp
                INNER JOIN (
                    SELECT plan_id
                    FROM study_plans
                    WHERE student_id = %s
                    ORDER BY created_at DESC
                    LIMIT 1
                ) latest ON sp.plan_id = latest.plan_id
                WHERE sp.student_id = %s
                ORDER BY sp.day_number ASC, sp.session_id ASC
                LIMIT 5
            """, (student_id, student_id))
            upcoming_sessions = cursor.fetchall()
            print(f"HOME TIMING: upcoming sessions = {time.perf_counter() - part_start:.3f}s", flush=True)

            part_start = time.perf_counter()
            cursor.execute("""
                SELECT COUNT(*) AS saved_materials
                FROM study_materials_history
                WHERE student_id = %s
            """, (student_id,))
            materials_count = cursor.fetchone()["saved_materials"]
            print(f"HOME TIMING: materials count = {time.perf_counter() - part_start:.3f}s", flush=True)

        quotes = [
            "Success is the sum of small efforts repeated every day.",
            "Don't stop until you are proud.",
            "Your future is created by what you do today.",
            "Study now, shine later.",
            "Believe in yourself and keep learning.",
            "Small progress is still progress.",
            "Consistent active recall turns effort into mastery.",
        ]

        recommendations = build_recommendations(subject_summary, quiz_stats, planner_stats)

        part_start = time.perf_counter()
        response = render_template(
            "index.html",
            total_subjects=subject_summary["total_subjects"],
            completed_subjects=subject_summary["completed_subjects"],
            completion_rate=subject_summary["completion_rate"],
            overall_marks_avg=subject_summary["overall_marks_avg"],
            gpa=subject_summary["gpa"],
            quizzes_attempted=quiz_stats["quizzes_attempted"],
            average_score=round(float(quiz_stats["average_score"]), 1),
            highest_score=round(float(quiz_stats["highest_score"]), 1),
            planner_stats=planner_stats,
            upcoming_sessions=upcoming_sessions,
            recent_quizzes=recent_quizzes,
            subjects=subject_summary["subjects"][:5],
            saved_materials=materials_count,
            recommendations=recommendations[:2],
            daily_quote=random.choice(quotes),
        )
        print(f"HOME TIMING: template = {time.perf_counter() - part_start:.3f}s", flush=True)
        print(f"HOME TIMING: TOTAL = {time.perf_counter() - total_start:.3f}s", flush=True)
        return response

    except Exception as exc:
        flash(_safe_error_message(exc, "Could not load dashboard metrics."), "error")
        return render_template(
            "index.html",
            total_subjects=0,
            completed_subjects=0,
            completion_rate=0,
            overall_marks_avg=0,
            gpa=0,
            quizzes_attempted=0,
            average_score=0,
            highest_score=0,
            planner_stats={"total_sessions": 0, "completed_sessions": 0},
            upcoming_sessions=[],
            recent_quizzes=[],
            subjects=[],
            saved_materials=0,
            recommendations=[],
            daily_quote="Small progress is still progress.",
        )


# ---------- AI PDF & NOTES SUMMARIZER ----------

@app.route("/summarizer", methods=["GET", "POST"])
@login_required
def summarizer():
    student_id = session["student_id"]
    summary_data = None
    summary = ""
    original_text = session.pop("transfer_notes", "") if request.method == "GET" else ""
    error = ""
    mode = request.form.get("mode", "concise")
    length = request.form.get("length", "medium")
    selected_subject_id = _parse_optional_int(request.form.get("subject_id"))
    save_result = request.form.get("save_result", "1") == "1"

    if request.method == "POST":
        raw_notes = request.form.get("notes", "")
        uploaded_file = request.files.get("file")
        try:
            resolved = resolve_study_text(raw_notes, uploaded_file)
            original_text = resolved["text"]
            summary_data = summarize_notes(original_text, mode=mode, length=length)
            summary_data["source_filename"] = resolved["filename"]
            summary_data["page_count"] = resolved["page_count"]
            summary_data["was_truncated"] = resolved.get("was_truncated", False)
            summary = summary_data["summary_text"]

            if save_result:
                title = (
                    resolved["filename"]
                    if resolved["filename"] != "Pasted Notes"
                    else (summary_data["key_topics"][0] if summary_data["key_topics"] else "Study Summary")
                )
                _save_material_history(
                    student_id,
                    "summary",
                    f"Summary: {title}",
                    original_text,
                    summary_data,
                    selected_subject_id,
                )
        except ValueError as exc:
            error = str(exc)
            original_text = raw_notes.strip()
        except Exception as exc:
            error = _safe_error_message(exc, "Could not generate summary.")
            original_text = raw_notes.strip()

    subjects_list = _get_student_subjects(student_id)
    history = _get_material_history(student_id, "summary", limit=6)

    return render_template(
        "summarizer.html",
        summary=summary,
        summary_data=summary_data,
        original_text=original_text,
        error=error,
        mode=mode,
        length=length,
        subjects=subjects_list,
        selected_subject_id=selected_subject_id,
        history=history,
    )


# ---------- PARAGRAPH & CONCEPT ANALYZER ----------

@app.route("/analyzer", methods=["GET", "POST"])
@login_required
def analyzer():
    student_id = session["student_id"]
    analysis = None
    original_text = session.pop("transfer_notes", "") if request.method == "GET" else ""
    error = ""
    selected_subject_id = _parse_optional_int(request.form.get("subject_id"))
    save_result = request.form.get("save_result", "1") == "1"

    if request.method == "POST":
        raw_notes = request.form.get("notes", "")
        uploaded_file = request.files.get("file")
        try:
            resolved = resolve_study_text(raw_notes, uploaded_file)
            original_text = resolved["text"]
            analysis = analyze_paragraph(original_text)
            analysis["source_filename"] = resolved["filename"]

            if save_result:
                topic_title = analysis["topics"][0]["name"] if analysis.get("topics") else "Paragraph Analysis"
                _save_material_history(
                    student_id,
                    "analysis",
                    f"Analysis: {topic_title}",
                    original_text,
                    analysis,
                    selected_subject_id,
                )
        except ValueError as exc:
            error = str(exc)
            original_text = raw_notes.strip()
        except Exception as exc:
            error = _safe_error_message(exc, "Could not analyze paragraph.")
            original_text = raw_notes.strip()

    subjects_list = _get_student_subjects(student_id)
    history = _get_material_history(student_id, "analysis", limit=6)

    return render_template(
        "analyzer.html",
        analysis=analysis,
        original_text=original_text,
        error=error,
        subjects=subjects_list,
        selected_subject_id=selected_subject_id,
        history=history,
    )


# ---------- IMPORTANT QUESTIONS GENERATOR (2, 5, 10 MARKS) ----------

@app.route("/question-generator", methods=["GET", "POST"])
@login_required
def question_generator():
    student_id = session["student_id"]
    question_bank = None
    questions = []
    original_text = session.pop("transfer_notes", "") if request.method == "GET" else ""
    error = ""
    marks_filter = request.form.get("marks_filter", "all")
    selected_subject_id = _parse_optional_int(request.form.get("subject_id"))
    save_result = request.form.get("save_result", "1") == "1"

    if request.method == "POST":
        raw_notes = request.form.get("notes", "")
        uploaded_file = request.files.get("file")
        try:
            resolved = resolve_study_text(raw_notes, uploaded_file)
            original_text = resolved["text"]
            question_bank = generate_important_questions(original_text, marks_filter=marks_filter)
            question_bank["source_filename"] = resolved["filename"]

            questions = [
                q["question"]
                for tier in ("two_mark", "five_mark", "ten_mark")
                for q in question_bank.get(tier, [])
            ]
            if not questions:
                error = "Could not generate questions from this text. Please add more detailed notes."
            elif save_result:
                first_topic = (
                    (question_bank.get("two_mark") or question_bank.get("five_mark") or question_bank.get("ten_mark") or [{}])[0]
                    .get("topic", "Important Questions")
                )
                _save_material_history(
                    student_id,
                    "questions",
                    f"Questions: {first_topic}",
                    original_text,
                    question_bank,
                    selected_subject_id,
                )
        except ValueError as exc:
            error = str(exc)
            original_text = raw_notes.strip()
        except Exception as exc:
            error = _safe_error_message(exc, "Could not generate questions.")
            original_text = raw_notes.strip()

    subjects_list = _get_student_subjects(student_id)
    history = _get_material_history(student_id, "questions", limit=6)

    return render_template(
        "question_generator.html",
        question_bank=question_bank,
        questions=questions,
        original_text=original_text,
        error=error,
        marks_filter=marks_filter,
        subjects=subjects_list,
        selected_subject_id=selected_subject_id,
        history=history,
    )


# ---------- DELETE SAVED MATERIAL ----------

@app.route("/materials/delete/<int:material_id>", methods=["POST"])
@login_required
def delete_material(material_id):
    try:
        with db_cursor(commit=True) as (cursor, _):
            cursor.execute(
                "DELETE FROM study_materials_history WHERE material_id = %s AND student_id = %s",
                (material_id, session["student_id"]),
            )
        flash("Saved item removed.", "success")
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not delete saved item."), "error")
    return redirect(request.referrer or url_for("progress"))


# ---------- SMART STUDY PLANNER ----------

@app.route("/planner", methods=["GET", "POST"])
@login_required
def planner():
    student_id = session["student_id"]
    plan = []
    error = ""
    subjects_text = ""
    hours = 3
    days = 7
    start_hour = 9
    plan_title = f"Study Plan ({date.today().strftime('%b %d')})"
    include_revision = True

    db_subjects = _get_student_subjects(student_id)

    if request.method == "POST":
        subjects_text = request.form.get("subjects", "").strip()
        plan_title = request.form.get("plan_title", "").strip() or plan_title
        include_revision = request.form.get("include_revision") == "on"
        selected_ids = request.form.getlist("subject_ids")

        try:
            hours = int(request.form.get("hours", 3))
            days = int(request.form.get("days", 7))
            start_hour = int(request.form.get("start_hour", 9))

            if not 1 <= hours <= 12:
                raise ValueError("Daily study hours must be between 1 and 12.")
            if not 1 <= days <= 30:
                raise ValueError("Plan duration must be between 1 and 30 days.")
            if not 5 <= start_hour <= 20:
                raise ValueError("Start hour must be between 5 AM (5) and 8 PM (20).")

            subject_payload = []
            db_by_id = {str(s["subject_id"]): s for s in db_subjects}
            seen_names = set()

            for sid in selected_ids:
                if sid in db_by_id:
                    item = db_by_id[sid]
                    seen_names.add(item["subject_name"].lower())
                    subject_payload.append(item)

            for line in subjects_text.splitlines():
                name = line.strip()
                if name and name.lower() not in seen_names:
                    seen_names.add(name.lower())
                    subject_payload.append({"subject_name": name, "priority": "Medium", "status": "Pending"})

            if not subject_payload:
                raise ValueError("Please select at least one saved subject or enter subjects below.")
            if len(subject_payload) > 15:
                raise ValueError("Please include at most 15 subjects in one timetable.")

            plan = generate_personalized_timetable(
                subject_payload,
                hours_per_day=hours,
                total_days=days,
                start_date=date.today(),
                start_hour=start_hour,
                include_revision=include_revision,
            )

            # Persist timetable & sessions to MySQL
            with db_cursor(commit=True) as (cursor, _):
                cursor.execute(
                    """
                    INSERT INTO study_plans
                    (student_id, plan_title, hours_per_day, total_days, start_date, start_hour)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (student_id, plan_title[:150], hours, days, date.today(), start_hour),
                )
                new_plan_id = cursor.lastrowid

                session_rows = []
                for day_block in plan:
                    for sess in day_block["sessions"]:
                        session_rows.append((
                            new_plan_id,
                            student_id,
                            day_block["day"],
                            day_block["date"],
                            sess["time_slot"],
                            sess["subject_name"][:150],
                            sess["focus_topic"][:200],
                            sess["priority"],
                            sess["duration_minutes"],
                        ))

                cursor.executemany(
                    """
                    INSERT INTO study_plan_sessions
                    (plan_id, student_id, day_number, session_date, time_slot, subject_name, focus_topic, priority, duration_minutes)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    session_rows,
                )

            flash("Personalized study timetable created and saved!", "success")
            return redirect(url_for("planner"))

        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            error = _safe_error_message(exc, "Could not generate study timetable.")

    # Load saved plans & active plan sessions
    saved_plans = []
    active_plan = None
    active_days = []
    requested_plan_id = _parse_optional_int(request.args.get("plan_id"))

    try:
        with db_cursor(dictionary=True) as (cursor, _):
            cursor.execute(
                """
                SELECT p.plan_id, p.plan_title, p.hours_per_day, p.total_days, p.start_date, p.created_at,
                       COUNT(s.session_id) AS total_sessions,
                       COALESCE(SUM(s.is_completed = 1), 0) AS completed_sessions
                FROM study_plans p
                LEFT JOIN study_plan_sessions s ON p.plan_id = s.plan_id
                WHERE p.student_id = %s
                GROUP BY p.plan_id
                ORDER BY p.created_at DESC
                LIMIT 8
                """,
                (student_id,),
            )
            saved_plans = cursor.fetchall()

            if saved_plans:
                active_plan = next(
                    (p for p in saved_plans if requested_plan_id and p["plan_id"] == requested_plan_id),
                    saved_plans[0],
                )
                cursor.execute(
                    """
                    SELECT session_id, day_number, session_date, time_slot, subject_name,
                           focus_topic, priority, duration_minutes, is_completed
                    FROM study_plan_sessions
                    WHERE plan_id = %s AND student_id = %s
                    ORDER BY day_number ASC, session_id ASC
                    """,
                    (active_plan["plan_id"], student_id),
                )
                sessions = cursor.fetchall()
                grouped = {}
                for row in sessions:
                    d_num = row["day_number"]
                    if d_num not in grouped:
                        s_date = row["session_date"]
                        date_label = s_date.strftime("%a, %b %d") if hasattr(s_date, "strftime") else str(s_date or "")
                        grouped[d_num] = {"day": d_num, "date_label": date_label, "sessions": []}
                    grouped[d_num]["sessions"].append(row)
                active_days = list(grouped.values())
    except Exception as exc:
        error = error or _safe_error_message(exc, "Could not load saved study plans.")

    return render_template(
        "planner.html",
        plan=plan,
        error=error,
        subjects_text=subjects_text,
        db_subjects=db_subjects,
        hours=hours,
        days=days,
        start_hour=start_hour,
        plan_title=plan_title,
        include_revision=include_revision,
        saved_plans=saved_plans,
        active_plan=active_plan,
        active_days=active_days,
    )


@app.route("/planner/session/<int:session_id>/toggle", methods=["POST"])
@login_required
def toggle_planner_session(session_id):
    student_id = session["student_id"]
    try:
        with db_cursor(dictionary=True, commit=True) as (cursor, _):
            cursor.execute(
                "SELECT is_completed FROM study_plan_sessions WHERE session_id = %s AND student_id = %s",
                (session_id, student_id),
            )
            row = cursor.fetchone()
            if not row:
                if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                    return jsonify({"ok": False, "error": "Session not found."}), 404
                abort(404)

            new_state = 0 if row["is_completed"] else 1
            cursor.execute(
                """
                UPDATE study_plan_sessions
                SET is_completed = %s,
                    completed_at = CASE WHEN %s = 1 THEN CURRENT_TIMESTAMP ELSE NULL END
                WHERE session_id = %s AND student_id = %s
                """,
                (new_state, new_state, session_id, student_id),
            )
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": True, "is_completed": bool(new_state)})
        return redirect(request.referrer or url_for("planner"))
    except Exception as exc:
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": str(exc)}), 500
        flash(_safe_error_message(exc, "Could not update session status."), "error")
        return redirect(url_for("planner"))


@app.route("/planner/delete/<int:plan_id>", methods=["POST"])
@login_required
def delete_planner(plan_id):
    try:
        with db_cursor(commit=True) as (cursor, _):
            cursor.execute(
                "DELETE FROM study_plans WHERE plan_id = %s AND student_id = %s",
                (plan_id, session["student_id"]),
            )
        flash("Study plan deleted.", "success")
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not delete study plan."), "error")
    return redirect(url_for("planner"))


# ---------- AI QUIZ GENERATOR ----------

@app.route("/quiz", methods=["GET", "POST"])
@login_required
def quiz():
    student_id = session["student_id"]
    questions = []
    review_items = []
    error = ""
    score = None
    percentage = None
    submitted = False
    original_text = session.pop("transfer_notes", "") if request.method == "GET" else ""
    quiz_token = ""
    quiz_name = request.form.get("quiz_name", "").strip()
    num_questions = 5
    difficulty = "medium"
    selected_subject_id = _parse_optional_int(request.form.get("subject_id"))

    subjects_list = _get_student_subjects(student_id)

    if request.method == "POST":
        action = request.form.get("action", "generate")

        if action == "generate":
            raw_notes = request.form.get("notes", "")
            uploaded_file = request.files.get("file")
            difficulty = request.form.get("difficulty", "medium").lower()
            try:
                num_questions = max(3, min(15, int(request.form.get("num_questions", 5))))
            except ValueError:
                num_questions = 5

            try:
                resolved = resolve_study_text(raw_notes, uploaded_file)
                original_text = resolved["text"]
                questions = generate_mcq_quiz(original_text, num_questions=num_questions, difficulty=difficulty)

                subj_name = next(
                    (s["subject_name"] for s in subjects_list if s["subject_id"] == selected_subject_id),
                    None,
                )
                resolved_quiz_name = quiz_name or (f"{subj_name} Quiz" if subj_name else (
                    resolved["filename"] if resolved["filename"] != "Pasted Notes" else "Smart Study Quiz"
                ))

                quiz_token = secrets.token_urlsafe(24)
                with db_cursor(commit=True) as (cursor, _):
                    # Clean up stale quiz sessions older than 2 days for this student
                    cursor.execute(
                        "DELETE FROM quiz_sessions WHERE student_id = %s AND created_at < (NOW() - INTERVAL 2 DAY)",
                        (student_id,),
                    )
                    cursor.execute(
                        """
                        INSERT INTO quiz_sessions (token, student_id, quiz_name, subject_id, difficulty, questions_json)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            quiz_token,
                            student_id,
                            resolved_quiz_name[:150],
                            selected_subject_id,
                            difficulty.capitalize(),
                            json.dumps(questions),
                        ),
                    )
                quiz_name = resolved_quiz_name
            except ValueError as exc:
                error = str(exc)
                original_text = raw_notes.strip()
            except Exception as exc:
                error = _safe_error_message(exc, "Could not generate quiz.")
                original_text = raw_notes.strip()

        elif action == "submit":
            quiz_token = request.form.get("quiz_token", "").strip()
            time_taken = _parse_optional_int(request.form.get("time_taken_seconds"))

            if not quiz_token:
                error = "Quiz session expired. Please generate a fresh quiz."
            else:
                try:
                    with db_cursor(dictionary=True, commit=True) as (cursor, _):
                        cursor.execute(
                            "SELECT * FROM quiz_sessions WHERE token = %s AND student_id = %s",
                            (quiz_token, student_id),
                        )
                        sess_row = cursor.fetchone()

                        if not sess_row:
                            error = "Please generate a quiz before submitting."
                        else:
                            questions = json.loads(sess_row["questions_json"])
                            submitted = True
                            score = 0
                            review_items = []

                            for idx, q in enumerate(questions):
                                raw_selected = request.form.get(f"q{idx}", "").strip()
                                opts = q.get("options", [])
                                selected = raw_selected
                                if raw_selected.isdigit():
                                    opt_idx = int(raw_selected)
                                    if 0 <= opt_idx < len(opts):
                                        selected = opts[opt_idx]
                                is_correct = selected.strip() == str(q["answer"]).strip()
                                if is_correct:
                                    score += 1
                                review_items.append({
                                    "question": q["question"],
                                    "options": opts,
                                    "selected": selected,
                                    "answer": q["answer"],
                                    "is_correct": is_correct,
                                    "explanation": q.get("explanation", ""),
                                    "question_type": q.get("question_type", "Concept"),
                                })

                            total_questions = len(questions)
                            percentage = round((score / max(1, total_questions)) * 100, 2)
                            quiz_name = sess_row["quiz_name"]
                            difficulty = sess_row["difficulty"]

                            cursor.execute(
                                """
                                INSERT INTO quiz_results
                                (student_id, quiz_name, total_questions, correct_answers, score_percentage,
                                 subject_id, difficulty, time_taken_seconds, details_json)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                                """,
                                (
                                    student_id,
                                    quiz_name,
                                    total_questions,
                                    score,
                                    percentage,
                                    sess_row["subject_id"],
                                    difficulty,
                                    time_taken,
                                    json.dumps(review_items),
                                ),
                            )
                            cursor.execute(
                                "DELETE FROM quiz_sessions WHERE token = %s AND student_id = %s",
                                (quiz_token, student_id),
                            )
                except Exception as exc:
                    error = _safe_error_message(exc, "Quiz score could not be saved.")

    return render_template(
        "quiz.html",
        questions=questions,
        review_items=review_items,
        error=error,
        score=score,
        percentage=percentage,
        submitted=submitted,
        original_text=original_text,
        quiz_token=quiz_token,
        quiz_name=quiz_name,
        num_questions=num_questions,
        difficulty=difficulty,
        subjects=subjects_list,
        selected_subject_id=selected_subject_id,
    )


@app.route("/quiz/review/<int:quiz_id>")
@login_required
def quiz_review(quiz_id):
    with db_cursor(dictionary=True) as (cursor, _):
        cursor.execute(
            """
            SELECT q.*, s.subject_name
            FROM quiz_results q
            LEFT JOIN subjects s ON q.subject_id = s.subject_id
            WHERE q.result_id = %s AND q.student_id = %s
            """,
            (quiz_id, session["student_id"]),
        )
        record = cursor.fetchone()

    if not record:
        abort(404)

    details = []
    if record.get("details_json"):
        try:
            details = json.loads(record["details_json"])
        except Exception:
            details = []

    return render_template(
        "quiz_review.html",
        quiz=record,
        details=details
    )



# ---------- SUBJECT MANAGEMENT & MARKS ----------

@app.route("/subjects", methods=["GET", "POST"])
@login_required
def subjects():
    student_id = session["student_id"]
    error = ""

    if request.method == "POST":
        subject_name = request.form.get("subject_name", "").strip()
        subject_code = request.form.get("subject_code", "").strip()[:30] or None
        priority = request.form.get("priority", "Medium").capitalize()
        if priority not in {"High", "Medium", "Low"}:
            priority = "Medium"
        exam_date_raw = request.form.get("exam_date", "").strip() or None
        if exam_date_raw:
            try:
                date.fromisoformat(exam_date_raw)
            except ValueError:
                exam_date_raw = None

        try:
            credits = max(1, min(10, int(request.form.get("credits") or 4)))
        except ValueError:
            credits = 4
        try:
            target_marks = max(40, min(100, int(request.form.get("target_marks") or 75)))
        except ValueError:
            target_marks = 75

        if not subject_name:
            error = "Please enter a subject name."
        elif len(subject_name) > 150:
            error = "Subject name must be within 150 characters."
        else:
            try:
                with db_cursor(commit=True) as (cursor, _):
                    cursor.execute(
                        """
                        SELECT subject_id FROM subjects
                        WHERE student_id = %s AND LOWER(subject_name) = LOWER(%s)
                        """,
                        (student_id, subject_name),
                    )
                    if cursor.fetchone():
                        error = "This subject is already added."
                    else:
                        cursor.execute(
                            """
                            INSERT INTO subjects
                            (student_id, subject_name, subject_code, credits, target_marks, priority, exam_date)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            """,
                            (student_id, subject_name, subject_code, credits, target_marks, priority, exam_date_raw),
                        )
                        flash(f"Added '{subject_name}' to your subjects.", "success")
                        return redirect(url_for("subjects"))
            except Exception as exc:
                error = _safe_error_message(exc, "Could not add subject.")

    try:
        rows = _get_student_subjects(student_id)
        summary = enrich_subjects(rows)
        return render_template("subjects.html", subjects=summary["subjects"], summary=summary, error=error)
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not load subjects."), "error")
        return render_template("subjects.html", subjects=[], summary=enrich_subjects([]), error=error)


@app.route("/subject/marks/<int:subject_id>", methods=["POST"])
@login_required
def save_subject_marks(subject_id):
    external_value = request.form.get("external_marks", "").strip()
    internal_value = request.form.get("internal_marks", "").strip()

    if external_value == "" or internal_value == "":
        flash("Please enter both External and Internal marks.", "error")
        return redirect(url_for("subjects"))

    try:
        external_marks = int(external_value)
        internal_marks = int(internal_value)
    except ValueError:
        flash("Marks must be whole numbers.", "error")
        return redirect(url_for("subjects"))

    if not 0 <= external_marks <= 80:
        flash("External marks must be between 0 and 80.", "error")
        return redirect(url_for("subjects"))

    if not 0 <= internal_marks <= 20:
        flash("Internal marks must be between 0 and 20.", "error")
        return redirect(url_for("subjects"))

    try:
        with db_cursor(commit=True) as (cursor, _):
            cursor.execute(
                """
                UPDATE subjects
                SET external_marks = %s, internal_marks = %s
                WHERE subject_id = %s AND student_id = %s
                """,
                (external_marks, internal_marks, subject_id, session["student_id"]),
            )
        flash("Subject marks saved.", "success")
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not save marks."), "error")

    return redirect(url_for("subjects"))


@app.route("/subject/update/<int:subject_id>", methods=["POST"])
@login_required
def update_subject_details(subject_id):
    priority = request.form.get("priority", "Medium").capitalize()
    if priority not in {"High", "Medium", "Low"}:
        priority = "Medium"
    exam_date_raw = request.form.get("exam_date", "").strip() or None
    if exam_date_raw:
        try:
            date.fromisoformat(exam_date_raw)
        except ValueError:
            exam_date_raw = None
    try:
        target_marks = max(40, min(100, int(request.form.get("target_marks") or 75)))
    except ValueError:
        target_marks = 75
    try:
        credits = max(1, min(10, int(request.form.get("credits") or 4)))
    except ValueError:
        credits = 4

    try:
        with db_cursor(commit=True) as (cursor, _):
            cursor.execute(
                """
                UPDATE subjects
                SET priority = %s, target_marks = %s, credits = %s, exam_date = %s
                WHERE subject_id = %s AND student_id = %s
                """,
                (priority, target_marks, credits, exam_date_raw, subject_id, session["student_id"]),
            )
        flash("Subject details updated.", "success")
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not update subject."), "error")
    return redirect(url_for("subjects"))


@app.route("/subject/toggle/<int:subject_id>", methods=["POST"])
@login_required
def toggle_subject(subject_id):
    try:
        with db_cursor(commit=True) as (cursor, _):
            cursor.execute(
                """
                UPDATE subjects
                SET status = CASE WHEN status = 'Completed' THEN 'Pending' ELSE 'Completed' END
                WHERE subject_id = %s AND student_id = %s
                """,
                (subject_id, session["student_id"]),
            )
        flash("Subject status updated.", "success")
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not update subject status."), "error")
    return redirect(url_for("subjects"))


@app.route("/subject/delete/<int:subject_id>", methods=["POST"])
@login_required
def delete_subject(subject_id):
    try:
        with db_cursor(commit=True) as (cursor, _):
            cursor.execute(
                "DELETE FROM subjects WHERE subject_id = %s AND student_id = %s",
                (subject_id, session["student_id"]),
            )
        flash("Subject removed.", "success")
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not delete subject."), "error")
    return redirect(url_for("subjects"))


# ---------- PROGRESS TRACKING & ANALYTICS ----------

@app.route("/progress")
@login_required
def progress():
    student_id = session["student_id"]
    try:
        subject_rows = _get_student_subjects(student_id)
        subject_summary = enrich_subjects(subject_rows)

        with db_cursor(dictionary=True) as (cursor, _):
            cursor.execute(
                """
                SELECT
                    COUNT(*) AS quizzes_attempted,
                    COALESCE(AVG(score_percentage), 0) AS average_score,
                    COALESCE(MAX(score_percentage), 0) AS highest_score
                FROM quiz_results
                WHERE student_id = %s
                """,
                (student_id,),
            )
            quiz_stats = cursor.fetchone()

            cursor.execute(
                """
                SELECT q.result_id AS quiz_id, q.quiz_name, q.total_questions, q.correct_answers,
                       q.score_percentage, q.difficulty, q.attempted_at, q.details_json,
                       s.subject_name
                FROM quiz_results q
                LEFT JOIN subjects s ON q.subject_id = s.subject_id
                WHERE q.student_id = %s
                ORDER BY q.attempted_at DESC
                """,
                (student_id,),
            )
            quiz_history = cursor.fetchall()

            cursor.execute(
                """
                SELECT COUNT(*) AS total_sessions,
                       COALESCE(SUM(is_completed = 1), 0) AS completed_sessions
                FROM study_plan_sessions
                WHERE student_id = %s
                """,
                (student_id,),
            )
            planner_stats = cursor.fetchone()

        saved_materials = _get_material_history(student_id, limit=12)
        recommendations = build_recommendations(subject_summary, quiz_stats, planner_stats)

        # Chart.js datasets
        chrono_quizzes = list(reversed(quiz_history[:12]))
        quiz_chart = {
            "labels": [
                q["attempted_at"].strftime("%b %d") if hasattr(q["attempted_at"], "strftime") else f"Quiz {i+1}"
                for i, q in enumerate(chrono_quizzes)
            ],
            "scores": [float(q["score_percentage"] or 0) for q in chrono_quizzes],
            "names": [q["quiz_name"] or "Quiz" for q in chrono_quizzes],
        }

        scored_subjects = [s for s in subject_summary["subjects"] if s["total_marks"] is not None]
        marks_chart = {
            "labels": [s["subject_name"][:22] for s in scored_subjects],
            "external": [int(s["external_marks"] or 0) for s in scored_subjects],
            "internal": [int(s["internal_marks"] or 0) for s in scored_subjects],
            "totals": [int(s["total_marks"] or 0) for s in scored_subjects],
        }

        return render_template(
            "progress.html",
            total_subjects=subject_summary["total_subjects"],
            completed_subjects=subject_summary["completed_subjects"],
            pending_subjects=subject_summary["pending_subjects"],
            overall_marks_avg=subject_summary["overall_marks_avg"],
            gpa=subject_summary["gpa"],
            quizzes_attempted=quiz_stats["quizzes_attempted"],
            average_score=round(float(quiz_stats["average_score"]), 2),
            highest_score=round(float(quiz_stats["highest_score"]), 2),
            quiz_history=quiz_history,
            planner_stats=planner_stats,
            saved_materials=saved_materials,
            recommendations=recommendations,
            quiz_chart_json=json.dumps(quiz_chart),
            marks_chart_json=json.dumps(marks_chart),
        )
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not load progress analytics."), "error")
        return render_template(
            "progress.html",
            total_subjects=0,
            completed_subjects=0,
            pending_subjects=0,
            overall_marks_avg=0,
            gpa=0,
            quizzes_attempted=0,
            average_score=0,
            highest_score=0,
            quiz_history=[],
            planner_stats={"total_sessions": 0, "completed_sessions": 0},
            saved_materials=[],
            recommendations=[],
            quiz_chart_json=json.dumps({"labels": [], "scores": [], "names": []}),
            marks_chart_json=json.dumps({"labels": [], "external": [], "internal": [], "totals": []}),
        )


# ---------- STUDENT PROFILE & ACCOUNT SECURITY ----------

@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    student_id = session["student_id"]

    if request.method == "POST":
        action = request.form.get("action", "update_profile")

        if action == "update_profile":
            name = request.form.get("student_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            course = request.form.get("course", "").strip()[:120] or None
            semester = request.form.get("semester", "").strip()[:50] or None
            institution = request.form.get("institution", "").strip()[:150] or None
            bio = request.form.get("bio", "").strip()[:500] or None
            try:
                daily_goal = max(0.5, min(14.0, float(request.form.get("daily_goal_hours") or 3.0)))
            except ValueError:
                daily_goal = 3.0

            if not name or not email:
                flash("Full name and email are required.", "error")
            elif not EMAIL_RE.match(email):
                flash("Please enter a valid email address.", "error")
            else:
                try:
                    with db_cursor(commit=True) as (cursor, _):
                        cursor.execute(
                            "SELECT student_id FROM students WHERE email = %s AND student_id <> %s",
                            (email, student_id),
                        )
                        if cursor.fetchone():
                            flash("That email address is already linked to another account.", "error")
                        else:
                            cursor.execute(
                                """
                                UPDATE students
                                SET student_name = %s, email = %s, course = %s,
                                    semester = %s, institution = %s, daily_goal_hours = %s, bio = %s
                                WHERE student_id = %s
                                """,
                                (name[:100], email[:100], course, semester, institution, daily_goal, bio, student_id),
                            )
                            session["student_name"] = name[:100]
                            flash("Profile updated successfully.", "success")
                except Exception as exc:
                    flash(_safe_error_message(exc, "Could not update profile."), "error")

        elif action == "change_password":
            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")

            if not current_pw or not new_pw or not confirm_pw:
                flash("Please fill in all password fields.", "error")
            elif len(new_pw) < 8:
                flash("New password must be at least 8 characters long.", "error")
            elif new_pw != confirm_pw:
                flash("New password and confirmation do not match.", "error")
            else:
                try:
                    with db_cursor(dictionary=True, commit=True) as (cursor, _):
                        cursor.execute(
                            "SELECT password_hash FROM students WHERE student_id = %s",
                            (student_id,),
                        )
                        row = cursor.fetchone()
                        if not row or not row["password_hash"] or not check_password_hash(row["password_hash"], current_pw):
                            flash("Current password is incorrect.", "error")
                        else:
                            cursor.execute(
                                "UPDATE students SET password_hash = %s WHERE student_id = %s",
                                (generate_password_hash(new_pw), student_id),
                            )
                            flash("Password updated securely.", "success")
                except Exception as exc:
                    flash(_safe_error_message(exc, "Could not update password."), "error")

        return redirect(url_for("profile"))

    student = {}
    stats = {"subjects": 0, "quizzes": 0, "materials": 0}
    try:
        with db_cursor(dictionary=True) as (cursor, _):
            cursor.execute(
                """
                SELECT student_id, student_name, email, course, semester, institution,
                       daily_goal_hours, bio, created_at
                FROM students
                WHERE student_id = %s
                """,
                (student_id,),
            )
            student = cursor.fetchone() or {}
            cursor.execute("SELECT COUNT(*) AS c FROM subjects WHERE student_id = %s", (student_id,))
            stats["subjects"] = cursor.fetchone()["c"]
            cursor.execute("SELECT COUNT(*) AS c FROM quiz_results WHERE student_id = %s", (student_id,))
            stats["quizzes"] = cursor.fetchone()["c"]
            cursor.execute("SELECT COUNT(*) AS c FROM study_materials_history WHERE student_id = %s", (student_id,))
            stats["materials"] = cursor.fetchone()["c"]
    except Exception as exc:
        flash(_safe_error_message(exc, "Could not load profile."), "error")

    return render_template("profile.html", student=student, stats=stats)


# ---------- AUTHENTICATION ----------

@app.route("/register", methods=["GET", "POST"])
def register():
    if "student_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            return render_template("register.html", error="Please fill all required fields.", name=name, email=email)
        if len(name) > 100:
            return render_template("register.html", error="Name must be 100 characters or less.", name=name, email=email)
        if not EMAIL_RE.match(email) or len(email) > 100:
            return render_template("register.html", error="Please enter a valid email address.", name=name, email=email)
        if len(password) < 8:
            return render_template("register.html", error="Password must contain at least 8 characters.", name=name, email=email)
        if confirm_password and password != confirm_password:
            return render_template("register.html", error="Passwords do not match.", name=name, email=email)

        try:
            with db_cursor(commit=True) as (cursor, _):
                cursor.execute("SELECT student_id FROM students WHERE email = %s", (email,))
                if cursor.fetchone():
                    return render_template("register.html", error="Email already registered. Please login.", name=name, email=email)

                hashed_password = generate_password_hash(password)
                cursor.execute(
                    "INSERT INTO students (student_name, email, password_hash) VALUES (%s, %s, %s)",
                    (name, email, hashed_password),
                )
            flash("Account created successfully! Please sign in.", "success")
            return redirect(url_for("login"))
        except Exception as exc:
            return render_template(
                "register.html",
                error=_safe_error_message(exc, "Could not create account."),
                name=name,
                email=email,
            )

    return render_template("register.html", name="", email="")



@app.route("/login", methods=["GET", "POST"])
def login():
    import time

    if "student_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            return render_template(
                "login.html",
                error="Please enter your email and password.",
                email=email
            )

        try:
            total_start = time.perf_counter()

            # Database query timing
            db_start = time.perf_counter()

            with db_cursor(dictionary=True) as (cursor, _):
                cursor.execute(
                    """
                    SELECT student_id, student_name, password_hash
                    FROM students
                    WHERE email = %s
                    LIMIT 1
                    """,
                    (email,)
                )
                student = cursor.fetchone()

            db_time = time.perf_counter() - db_start

            # Password verification timing
            hash_start = time.perf_counter()

            valid_password = (
                student
                and student["password_hash"]
                and check_password_hash(
                    student["password_hash"], password
                )
            )

            hash_time = time.perf_counter() - hash_start

            if valid_password:
                csrf = session.get("_csrf_token")
                session.clear()

                if csrf:
                    session["_csrf_token"] = csrf

                session["student_id"] = student["student_id"]
                session["student_name"] = student["student_name"]

                app.logger.info(
                    "LOGIN TIMING: DB=%.3fs HASH=%.3fs TOTAL=%.3fs",
                    db_time,
                    hash_time,
                    time.perf_counter() - total_start
                )

                return redirect(url_for("home"))

            app.logger.info(
                "LOGIN TIMING: DB=%.3fs HASH=%.3fs TOTAL=%.3fs",
                db_time,
                hash_time,
                time.perf_counter() - total_start
            )

            return render_template(
                "login.html",
                error="Invalid email or password.",
                email=email
            )

        except Exception as exc:
            app.logger.exception("Login processing failed")

            return render_template(
                "login.html",
                error=_safe_error_message(
                    exc,
                    "Login service temporarily unavailable."
                ),
                email=email
            )

    return render_template("login.html", email="")



@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ---------- DATABASE TEST ----------

@app.route("/db-test")
@login_required
def db_test():
    try:
        connection = get_db_connection()
        connection.close()
        return "MySQL Database Connected Successfully!"
    except Exception as exc:
        return _safe_error_message(exc, "Database Connection Error"), 500


# ---------- RUN APPLICATION ----------

if __name__ == "__main__":
    run_safe_migrations()
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=(APP_ENV != "production"))
