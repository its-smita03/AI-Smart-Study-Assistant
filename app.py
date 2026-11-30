
from functools import wraps
from flask import Flask, render_template, request, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash
from io import BytesIO
import re
import random
from collections import Counter
import mysql.connector
from pypdf import PdfReader
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Local development can use the fallback key.
# Set a strong SECRET_KEY in the .env file before deployment.
APP_ENV = os.getenv("APP_ENV", "development").lower()
SECRET_KEY = os.getenv("SECRET_KEY")

if APP_ENV == "production" and not SECRET_KEY:
    raise RuntimeError("Set SECRET_KEY in the hosting environment.")

app.secret_key = SECRET_KEY or "local-development-key-change-before-deployment"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = APP_ENV == "production"


# ---------- MYSQL DATABASE CONNECTION ----------

def get_db_connection():
    db_password = os.getenv("DB_PASSWORD")
    if not db_password:
        raise RuntimeError("DB_PASSWORD is missing. Add it to your .env file.")

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "studyai_user"),
        password=db_password,
        database=os.getenv("DB_NAME", "smart_study_assistant"),
        connection_timeout=10
    )


def ensure_subject_marks_columns():
    """Add marks columns to an existing subjects table if they are missing."""
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("SHOW COLUMNS FROM subjects LIKE 'external_marks'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE subjects ADD COLUMN external_marks INT NULL")

        cursor.execute("SHOW COLUMNS FROM subjects LIKE 'internal_marks'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE subjects ADD COLUMN internal_marks INT NULL")

        connection.commit()
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


# ---------- LOGIN PROTECTION ----------

def login_required(route_function):
    @wraps(route_function)
    def wrapper(*args, **kwargs):
        if "student_id" not in session:
            return redirect(url_for("login"))
        return route_function(*args, **kwargs)
    return wrapper


# ---------- FILE TEXT EXTRACTION ----------

def extract_text(file):
    filename = file.filename.lower()

    if filename.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        pdf = PdfReader(BytesIO(file.read()))
        return " ".join(
            page.extract_text() or ""
            for page in pdf.pages
        )

    raise ValueError("Only PDF and TXT files are supported.")


# ---------- NOTE SUMMARIZER ----------

def summarize_text(text):
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", text)

    if len(sentences) <= 3:
        return text

    stop_words = {
        "the", "is", "are", "was", "were", "a", "an", "and",
        "or", "but", "in", "on", "at", "to", "of", "for",
        "with", "by", "from", "as", "it", "this", "that",
        "be", "been", "being", "has", "have", "had", "can",
        "will", "would", "should", "do", "does", "did"
    }

    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

    useful_words = [
        word for word in words
        if word not in stop_words
    ]

    frequency = Counter(useful_words)
    max_frequency = max(frequency.values()) if frequency else 1

    for word in frequency:
        frequency[word] /= max_frequency

    scores = []

    for index, sentence in enumerate(sentences):
        sentence_words = re.findall(
            r"\b[a-zA-Z]+\b",
            sentence.lower()
        )

        score = sum(
            frequency.get(word, 0)
            for word in sentence_words
        )

        scores.append((score, index, sentence))

    count = min(
        max(2, round(len(sentences) * 0.30)),
        len(sentences)
    )

    selected = sorted(
        sorted(scores, reverse=True)[:count],
        key=lambda item: item[1]
    )

    return " ".join(item[2] for item in selected)


# ---------- QUESTION GENERATOR ----------

def generate_questions(text):
    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?])\s+", text)
    questions = []

    for sentence in sentences:
        sentence = sentence.strip()

        if len(sentence.split()) < 5:
            continue

        definition = re.match(
            r"^([A-Z][A-Za-z0-9 -]{1,55}?)\s+(is|are)\s+",
            sentence
        )

        if definition:
            subject = definition.group(1).strip()

            question = (
                f"What is {subject}?"
                if definition.group(2) == "is"
                else f"What are {subject}?"
            )

        elif re.search(
            r"\bused for\b|\bused to\b",
            sentence,
            re.I
        ):
            subject = sentence.split(" is ")[0].strip()
            question = f"What is the use of {subject}?"

        elif "because" in sentence.lower():
            question = (
                f"Why does the following happen: {sentence}"
            )

        else:
            question = (
                f"Explain the following statement: {sentence}"
            )

        if question not in questions:
            questions.append(question)

        if len(questions) == 10:
            break

    return questions


# ---------- SMART STUDY PLANNER ----------

def create_study_plan(subjects, hours_per_day, total_days):
    plan = []
    subject_index = 0

    for day in range(1, total_days + 1):
        sessions = []

        for hour in range(1, hours_per_day + 1):
            subject = subjects[
                subject_index % len(subjects)
            ]

            sessions.append({
                "time": f"Session {hour} ({hour}:00 hour)",
                "subject": subject
            })

            subject_index += 1

        plan.append({
            "day": day,
            "sessions": sessions
        })

    return plan


# ---------- QUIZ GENERATOR ----------

def generate_quiz(text):
    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?])\s+", text)

    stop_words = {
        "the", "is", "are", "was", "were", "a", "an", "and",
        "or", "but", "in", "on", "at", "to", "of", "for",
        "with", "by", "from", "as", "it", "this", "that",
        "be", "been", "being", "has", "have", "had", "can",
        "will", "would", "should", "do", "does", "did",
        "its", "their", "they", "which", "who", "what"
    }

    words = list(dict.fromkeys(
        word for word in re.findall(
            r"\b[A-Za-z]{4,}\b",
            text
        )
        if word.lower() not in stop_words
    ))

    if len(words) < 4:
        return []

    quiz = []

    for sentence in sentences:
        sentence = sentence.strip()

        sentence_words = re.findall(
            r"\b[A-Za-z]{4,}\b",
            sentence
        )

        candidates = [
            word for word in sentence_words
            if word.lower() not in stop_words
        ]

        if len(sentence.split()) < 6 or not candidates:
            continue

        answer = max(candidates, key=len)

        distractors = [
            word for word in words
            if word.lower() != answer.lower()
            and word.lower() not in [
                item.lower() for item in candidates
            ]
        ]

        distractors = list(dict.fromkeys(distractors))

        if len(distractors) < 3:
            continue

        options = [answer] + distractors[:3]
        random.shuffle(options)

        question_text = re.sub(
            r"\b" + re.escape(answer) + r"\b",
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )

        quiz.append({
            "question": question_text,
            "options": options,
            "answer": answer
        })

        if len(quiz) == 5:
            break

    return quiz


# ---------- HOME DASHBOARD ----------

@app.route("/")
@login_required
def home():
    conn = None
    cursor = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        student_id = session["student_id"]

        # Subject statistics
        cursor.execute("""
            SELECT
                COUNT(*) AS total_subjects,
                COALESCE(
                    SUM(status = 'Completed'), 0
                ) AS completed_subjects
            FROM subjects
            WHERE student_id = %s
        """, (student_id,))

        subject_stats = cursor.fetchone()

        # Quiz statistics
        cursor.execute("""
            SELECT
                COUNT(*) AS quizzes_attempted,
                COALESCE(AVG(score_percentage), 0) AS average_score,
                COALESCE(MAX(score_percentage), 0) AS highest_score
            FROM quiz_results
            WHERE student_id = %s
        """, (student_id,))

        quiz_stats = cursor.fetchone()

        # Daily motivational quotes
        quotes = [
            "Success is the sum of small efforts repeated every day.",
            "Don't stop until you are proud.",
            "Your future is created by what you do today.",
            "Study now, shine later.",
            "Believe in yourself and keep learning.",
            "Small progress is still progress.",
            "Dream big, work hard and stay focused."
        ]

        daily_quote = random.choice(quotes)

        return render_template(
            "index.html",
            student_name=session["student_name"],
            total_subjects=subject_stats["total_subjects"],
            completed_subjects=subject_stats["completed_subjects"],
            quizzes_attempted=quiz_stats["quizzes_attempted"],
            average_score=round(
                float(quiz_stats["average_score"]), 1
            ),
            highest_score=round(
                float(quiz_stats["highest_score"]), 1
            ),
            daily_quote=daily_quote
        )

    except Exception as e:
        return "Dashboard Error: " + str(e)

    finally:
        if cursor:
            cursor.close()

        if conn:
            conn.close()


# ---------- NOTE SUMMARIZER ROUTE ----------

@app.route("/summarizer", methods=["GET", "POST"])
@login_required
def summarizer():
    summary = ""
    original_text = ""
    error = ""

    if request.method == "POST":
        original_text = request.form.get(
            "notes", ""
        ).strip()

        uploaded_file = request.files.get("file")

        try:
            if uploaded_file and uploaded_file.filename:
                original_text = extract_text(uploaded_file)

            if not original_text:
                error = (
                    "Please enter notes or upload a PDF/TXT file."
                )

            elif len(original_text) > 100000:
                error = (
                    "Notes are too long. Please use a smaller file."
                )

            else:
                summary = summarize_text(original_text)

                if not summary:
                    error = "Could not generate a summary."

        except Exception as e:
            error = str(e)

    return render_template(
        "summarizer.html",
        summary=summary,
        original_text=original_text if not error else "",
        error=error
    )


# ---------- QUESTION GENERATOR ROUTE ----------

@app.route(
    "/question-generator",
    methods=["GET", "POST"]
)
@login_required
def question_generator():
    questions = []
    original_text = ""
    error = ""

    if request.method == "POST":
        original_text = request.form.get(
            "notes", ""
        ).strip()

        uploaded_file = request.files.get("file")

        try:
            if uploaded_file and uploaded_file.filename:
                original_text = extract_text(uploaded_file)

            if not original_text:
                error = (
                    "Please enter notes or upload a PDF/TXT file."
                )

            elif len(original_text) > 100000:
                error = (
                    "Notes are too long. Please use a smaller file."
                )

            else:
                questions = generate_questions(original_text)

                if not questions:
                    error = (
                        "Could not generate questions. "
                        "Please enter more detailed notes."
                    )

        except Exception as e:
            error = str(e)

    return render_template(
        "question_generator.html",
        questions=questions,
        original_text=original_text if not error else "",
        error=error
    )


# ---------- STUDY PLANNER ROUTE ----------

@app.route("/planner", methods=["GET", "POST"])
@login_required
def planner():
    plan = []
    error = ""
    subjects_text = ""
    hours = 3
    days = 7

    if request.method == "POST":
        subjects_text = request.form.get(
            "subjects", ""
        ).strip()

        try:
            hours = int(request.form.get("hours", 3))
            days = int(request.form.get("days", 7))

            subjects = [
                subject.strip()
                for subject in subjects_text.splitlines()
                if subject.strip()
            ]

            if not subjects:
                error = "Please enter at least one subject."

            elif len(subjects) > 10:
                error = (
                    "Please enter a maximum of 10 subjects."
                )

            elif not 1 <= hours <= 12:
                error = (
                    "Study hours must be between 1 and 12."
                )

            elif not 1 <= days <= 30:
                error = (
                    "Plan duration must be between 1 and 30 days."
                )

            else:
                plan = create_study_plan(
                    subjects, hours, days
                )

        except ValueError:
            error = (
                "Please enter valid numbers for study hours and days."
            )

    return render_template(
        "planner.html",
        plan=plan,
        error=error,
        subjects_text=subjects_text,
        hours=hours,
        days=days
    )


# ---------- QUIZ ROUTE WITH MYSQL SCORE SAVING ----------

@app.route("/quiz", methods=["GET", "POST"])
@login_required
def quiz():
    questions = []
    error = ""
    score = None
    submitted = False
    original_text = ""

    if request.method == "POST":
        action = request.form.get("action")

        if action == "generate":
            original_text = request.form.get(
                "notes", ""
            ).strip()

            uploaded_file = request.files.get("file")

            try:
                if uploaded_file and uploaded_file.filename:
                    original_text = extract_text(uploaded_file)

                if not original_text:
                    error = (
                        "Please enter notes or upload a PDF/TXT file."
                    )

                elif len(original_text) > 100000:
                    error = (
                        "Notes are too long. Please use a smaller file."
                    )

                else:
                    questions = generate_quiz(original_text)

                    if not questions:
                        error = (
                            "Not enough suitable content. "
                            "Please enter longer notes."
                        )

                    else:
                        session["quiz_answers"] = [
                            q["answer"] for q in questions
                        ]

                        session["quiz_questions"] = questions

            except Exception as e:
                error = str(e)

        elif action == "submit":
            questions = session.get(
                "quiz_questions", []
            )

            answers = session.get(
                "quiz_answers", []
            )

            if (
                questions
                and answers
                and len(questions) == len(answers)
            ):
                submitted = True
                score = 0

                for i, correct in enumerate(answers):
                    selected = request.form.get(f"q{i}")

                    if selected == correct:
                        score += 1

                total_questions = len(answers)

                percentage = (
                    score / total_questions
                ) * 100

                connection = None
                cursor = None

                try:
                    connection = get_db_connection()
                    cursor = connection.cursor()

                    cursor.execute(
                        """
                        INSERT INTO quiz_results
                        (
                            student_id,
                            quiz_name,
                            total_questions,
                            correct_answers,
                            score_percentage
                        )
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (
                            session["student_id"],
                            "Smart Study Quiz",
                            total_questions,
                            score,
                            percentage
                        )
                    )

                    connection.commit()

                    session.pop("quiz_answers", None)
                    session.pop("quiz_questions", None)

                except Exception as e:
                    if connection:
                        connection.rollback()

                    error = (
                        "Score could not be saved: " + str(e)
                    )

                finally:
                    if cursor:
                        cursor.close()

                    if connection:
                        connection.close()

            else:
                error = (
                    "Please generate a quiz before submitting."
                )

    return render_template(
        "quiz.html",
        questions=questions,
        error=error,
        score=score,
        submitted=submitted,
        original_text=original_text
    )


# ---------- SUBJECT MANAGEMENT ----------

@app.route("/subjects", methods=["GET", "POST"])
@login_required
def subjects():
    connection = None
    cursor = None
    error = ""

    try:
        ensure_subject_marks_columns()
    except Exception as e:
        return "Subject Marks Database Setup Error: " + str(e)

    if request.method == "POST":
        subject_name = request.form.get(
            "subject_name", ""
        ).strip()

        if not subject_name:
            error = "Please enter a subject name."

        elif len(subject_name) > 150:
            error = (
                "Subject name must be within 150 characters."
            )

        else:
            try:
                connection = get_db_connection()
                cursor = connection.cursor()

                cursor.execute(
                    """
                    SELECT subject_id
                    FROM subjects
                    WHERE student_id = %s
                    AND LOWER(subject_name) = LOWER(%s)
                    """,
                    (
                        session["student_id"],
                        subject_name
                    )
                )

                if cursor.fetchone():
                    error = "This subject is already added."

                else:
                    cursor.execute(
                        """
                        INSERT INTO subjects
                        (student_id, subject_name)
                        VALUES (%s, %s)
                        """,
                        (
                            session["student_id"],
                            subject_name
                        )
                    )

                    connection.commit()

            except Exception as e:
                error = "Could not add subject: " + str(e)

            finally:
                if cursor:
                    cursor.close()

                if connection:
                    connection.close()

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT
                subject_id,
                subject_name,
                status,
                external_marks,
                internal_marks,
                created_at
            FROM subjects
            WHERE student_id = %s
            ORDER BY created_at DESC
            """,
            (session["student_id"],)
        )

        subject_list = cursor.fetchall()

        return render_template(
            "subjects.html",
            subjects=subject_list,
            error=error
        )

    except Exception as e:
        return "Subject Database Error: " + str(e)

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ---------- SAVE SUBJECT MARKS ----------

@app.route("/subject/marks/<int:subject_id>", methods=["POST"])
@login_required
def save_subject_marks(subject_id):
    external_value = request.form.get("external_marks", "").strip()
    internal_value = request.form.get("internal_marks", "").strip()

    if external_value == "" or internal_value == "":
        return "Please enter both External and Internal marks.", 400

    try:
        external_marks = int(external_value)
        internal_marks = int(internal_value)
    except ValueError:
        return "Marks must be whole numbers.", 400

    if not 0 <= external_marks <= 80:
        return "External marks must be between 0 and 80.", 400

    if not 0 <= internal_marks <= 20:
        return "Internal marks must be between 0 and 20.", 400

    connection = None
    cursor = None
    try:
        ensure_subject_marks_columns()
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE subjects
            SET external_marks = %s, internal_marks = %s
            WHERE subject_id = %s AND student_id = %s
            """,
            (external_marks, internal_marks, subject_id, session["student_id"])
        )
        connection.commit()
    except Exception as e:
        if connection:
            connection.rollback()
        return "Could not save marks: " + str(e), 500
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()

    return redirect(url_for("subjects"))


# ---------- UPDATE SUBJECT STATUS ----------

@app.route(
    "/subject/toggle/<int:subject_id>",
    methods=["POST"]
)
@login_required
def toggle_subject(subject_id):
    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            UPDATE subjects
            SET status = CASE
                WHEN status = 'Completed' THEN 'Pending'
                ELSE 'Completed'
            END
            WHERE subject_id = %s
            AND student_id = %s
            """,
            (
                subject_id,
                session["student_id"]
            )
        )

        connection.commit()

    except Exception as e:
        return "Could not update subject: " + str(e)

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()

    return redirect(url_for("subjects"))


# ---------- DELETE SUBJECT ----------

@app.route(
    "/subject/delete/<int:subject_id>",
    methods=["POST"]
)
@login_required
def delete_subject(subject_id):
    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            DELETE FROM subjects
            WHERE subject_id = %s
            AND student_id = %s
            """,
            (
                subject_id,
                session["student_id"]
            )
        )

        connection.commit()

    except Exception as e:
        return "Could not delete subject: " + str(e)

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()

    return redirect(url_for("subjects"))


# ---------- PROGRESS TRACKER ----------

@app.route("/progress")
@login_required
def progress():
    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT
                COUNT(*) AS quizzes_attempted,
                COALESCE(AVG(score_percentage), 0) AS average_score,
                COALESCE(MAX(score_percentage), 0) AS highest_score
            FROM quiz_results
            WHERE student_id = %s
            """,
            (session["student_id"],)
        )

        result = cursor.fetchone()

        cursor.execute(
            """
            SELECT
                quiz_name,
                total_questions,
                correct_answers,
                score_percentage,
                attempted_at
            FROM quiz_results
            WHERE student_id = %s
            ORDER BY attempted_at DESC
            """,
            (session["student_id"],)
        )

        quiz_history = cursor.fetchall()

        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_subjects,
                COALESCE(
                    SUM(status = 'Completed'), 0
                ) AS completed_subjects
            FROM subjects
            WHERE student_id = %s
            """,
            (session["student_id"],)
        )

        subject_result = cursor.fetchone()

        return render_template(
            "progress.html",
            total_subjects=subject_result["total_subjects"],
            completed_subjects=subject_result["completed_subjects"],
            quizzes_attempted=result["quizzes_attempted"],
            average_score=round(
                float(result["average_score"]), 2
            ),
            highest_score=round(
                float(result["highest_score"]), 2
            ),
            quiz_history=quiz_history
        )

    except Exception as e:
        return "Progress Database Error: " + str(e)

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ---------- STUDENT REGISTRATION ----------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not name or not email or not password:
            return render_template(
                "register.html",
                error="Please fill all fields."
            )

        if len(password) < 8:
            return render_template(
                "register.html",
                error=(
                    "Password must contain at least 8 characters."
                )
            )

        connection = None
        cursor = None

        try:
            connection = get_db_connection()
            cursor = connection.cursor()

            cursor.execute(
                """
                SELECT student_id
                FROM students
                WHERE email = %s
                """,
                (email,)
            )

            if cursor.fetchone():
                return render_template(
                    "register.html",
                    error=(
                        "Email already registered. Please login."
                    )
                )

            hashed_password = generate_password_hash(password)

            cursor.execute(
                """
                INSERT INTO students
                (student_name, email, password_hash)
                VALUES (%s, %s, %s)
                """,
                (
                    name,
                    email,
                    hashed_password
                )
            )

            connection.commit()

            return redirect(url_for("login"))

        except Exception as e:
            if connection:
                connection.rollback()

            return render_template(
                "register.html",
                error=str(e)
            )

        finally:
            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template("register.html")


# ---------- STUDENT LOGIN ----------

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        connection = None
        cursor = None

        try:
            connection = get_db_connection()
            cursor = connection.cursor(dictionary=True)

            cursor.execute(
                """
                SELECT *
                FROM students
                WHERE email = %s
                """,
                (email,)
            )

            student = cursor.fetchone()

            if (
                student
                and student["password_hash"]
                and check_password_hash(
                    student["password_hash"],
                    password
                )
            ):
                session.clear()

                session["student_id"] = student["student_id"]
                session["student_name"] = student["student_name"]

                return redirect(url_for("home"))

            return render_template(
                "login.html",
                error="Invalid email or password."
            )

        except Exception as e:
            return render_template(
                "login.html",
                error=str(e)
            )

        finally:
            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template("login.html")


# ---------- STUDENT LOGOUT ----------

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- DATABASE TEST ----------

@app.route("/db-test")
@login_required
def db_test():
    try:
        connection = get_db_connection()
        connection.close()

        return "MySQL Database Connected Successfully!"

    except Exception as e:
        return "Database Connection Error: " + str(e)


# ---------- RUN APPLICATION ----------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true"
    )
