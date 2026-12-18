"""Safe, idempotent MySQL schema migration runner.

Migration Plan (Zero Data Loss):
- Preserves all existing tables (`students`, `subjects`, `quiz_results`) and rows.
- Uses strictly additive `ADD COLUMN` checks via INFORMATION_SCHEMA.
- Losslessly widens `subjects.subject_name` from VARCHAR(100) to VARCHAR(150).
- Creates new supporting tables with `CREATE TABLE IF NOT EXISTS`:
  * `study_materials_history` (saved summaries, analyses, question sets)
  * `study_plans` (persisted study timetables)
  * `study_plan_sessions` (individual timetable slots with completion status)
  * `quiz_sessions` (server-side active quiz storage to avoid 4KB cookie limits)
"""

import threading
from db.connection import get_db_connection

_MIGRATION_LOCK = threading.Lock()
_MIGRATIONS_DONE = False


def _column_info(cursor, table_name, column_name):
    cursor.execute(
        """
        SELECT CHARACTER_MAXIMUM_LENGTH, COLUMN_TYPE
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME = %s
          AND COLUMN_NAME = %s
        """,
        (table_name, column_name),
    )
    return cursor.fetchone()


def _add_column_if_missing(cursor, table_name, column_name, definition):
    if _column_info(cursor, table_name, column_name) is None:
        cursor.execute(f"ALTER TABLE `{table_name}` ADD COLUMN `{column_name}` {definition}")


def _add_index_if_missing(cursor, table_name, index_name, columns_sql):
    cursor.execute(
        """
        SELECT 1
        FROM INFORMATION_SCHEMA.STATISTICS
        WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME = %s
          AND INDEX_NAME = %s
        LIMIT 1
        """,
        (table_name, index_name),
    )
    if cursor.fetchone() is None:
        cursor.execute(f"ALTER TABLE `{table_name}` ADD INDEX `{index_name}` ({columns_sql})")


def run_safe_migrations(force=False):
    """Run all additive migrations idempotently."""
    global _MIGRATIONS_DONE
    if _MIGRATIONS_DONE and not force:
        return

    with _MIGRATION_LOCK:
        if _MIGRATIONS_DONE and not force:
            return

        conn = None
        cursor = None
        try:
            conn = get_db_connection()
            cursor = conn.cursor()

            # 1. Safe additive upgrades to `students`
            _add_column_if_missing(cursor, "students", "course", "VARCHAR(120) NULL")
            _add_column_if_missing(cursor, "students", "semester", "VARCHAR(50) NULL")
            _add_column_if_missing(cursor, "students", "institution", "VARCHAR(150) NULL")
            _add_column_if_missing(cursor, "students", "daily_goal_hours", "DECIMAL(4,2) NOT NULL DEFAULT 3.00")
            _add_column_if_missing(cursor, "students", "bio", "VARCHAR(500) NULL")
            _add_column_if_missing(
                cursor,
                "students",
                "updated_at",
                "TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP",
            )

            # 2. Safe additive upgrades to `subjects`
            _add_column_if_missing(cursor, "subjects", "external_marks", "INT NULL")
            _add_column_if_missing(cursor, "subjects", "internal_marks", "INT NULL")

            subj_name_info = _column_info(cursor, "subjects", "subject_name")
            if subj_name_info and subj_name_info[0] is not None and int(subj_name_info[0]) < 150:
                cursor.execute("ALTER TABLE `subjects` MODIFY COLUMN `subject_name` VARCHAR(150) NOT NULL")

            _add_column_if_missing(cursor, "subjects", "subject_code", "VARCHAR(30) NULL")
            _add_column_if_missing(cursor, "subjects", "credits", "INT NOT NULL DEFAULT 4")
            _add_column_if_missing(cursor, "subjects", "target_marks", "INT NOT NULL DEFAULT 75")
            _add_column_if_missing(cursor, "subjects", "priority", "VARCHAR(20) NOT NULL DEFAULT 'Medium'")
            _add_column_if_missing(cursor, "subjects", "exam_date", "DATE NULL")

            # 3. Safe additive upgrades to `quiz_results`
            _add_column_if_missing(cursor, "quiz_results", "subject_id", "INT NULL")
            _add_column_if_missing(cursor, "quiz_results", "difficulty", "VARCHAR(20) NOT NULL DEFAULT 'Medium'")
            _add_column_if_missing(cursor, "quiz_results", "time_taken_seconds", "INT NULL")
            _add_column_if_missing(cursor, "quiz_results", "details_json", "MEDIUMTEXT NULL")
            _add_index_if_missing(cursor, "quiz_results", "idx_quiz_student_attempted", "`student_id`, `attempted_at`")

            # 4. New supporting tables
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS `study_materials_history` (
                    `material_id` INT NOT NULL AUTO_INCREMENT,
                    `student_id` INT NOT NULL,
                    `subject_id` INT NULL,
                    `tool_type` VARCHAR(40) NOT NULL,
                    `title` VARCHAR(200) NOT NULL,
                    `source_excerpt` TEXT NULL,
                    `result_json` MEDIUMTEXT NOT NULL,
                    `created_at` TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (`material_id`),
                    KEY `idx_materials_student_type` (`student_id`, `tool_type`, `created_at`),
                    CONSTRAINT `fk_materials_student`
                        FOREIGN KEY (`student_id`) REFERENCES `students` (`student_id`) ON DELETE CASCADE,
                    CONSTRAINT `fk_materials_subject`
                        FOREIGN KEY (`subject_id`) REFERENCES `subjects` (`subject_id`) ON DELETE SET NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS `study_plans` (
                    `plan_id` INT NOT NULL AUTO_INCREMENT,
                    `student_id` INT NOT NULL,
                    `plan_title` VARCHAR(150) NOT NULL,
                    `hours_per_day` INT NOT NULL,
                    `total_days` INT NOT NULL,
                    `start_date` DATE NOT NULL,
                    `start_hour` INT NOT NULL DEFAULT 9,
                    `created_at` TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (`plan_id`),
                    KEY `idx_plans_student` (`student_id`, `created_at`),
                    CONSTRAINT `fk_plans_student`
                        FOREIGN KEY (`student_id`) REFERENCES `students` (`student_id`) ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS `study_plan_sessions` (
                    `session_id` INT NOT NULL AUTO_INCREMENT,
                    `plan_id` INT NOT NULL,
                    `student_id` INT NOT NULL,
                    `day_number` INT NOT NULL,
                    `session_date` DATE NULL,
                    `time_slot` VARCHAR(80) NOT NULL,
                    `subject_name` VARCHAR(150) NOT NULL,
                    `focus_topic` VARCHAR(200) NULL,
                    `priority` VARCHAR(20) NOT NULL DEFAULT 'Medium',
                    `duration_minutes` INT NOT NULL DEFAULT 60,
                    `is_completed` TINYINT(1) NOT NULL DEFAULT 0,
                    `completed_at` TIMESTAMP NULL,
                    PRIMARY KEY (`session_id`),
                    KEY `idx_sessions_plan_day` (`plan_id`, `day_number`),
                    KEY `idx_sessions_student_done` (`student_id`, `is_completed`),
                    CONSTRAINT `fk_sessions_plan`
                        FOREIGN KEY (`plan_id`) REFERENCES `study_plans` (`plan_id`) ON DELETE CASCADE,
                    CONSTRAINT `fk_sessions_student`
                        FOREIGN KEY (`student_id`) REFERENCES `students` (`student_id`) ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS `quiz_sessions` (
                    `token` VARCHAR(64) NOT NULL,
                    `student_id` INT NOT NULL,
                    `quiz_name` VARCHAR(150) NOT NULL,
                    `subject_id` INT NULL,
                    `difficulty` VARCHAR(20) NOT NULL DEFAULT 'Medium',
                    `questions_json` MEDIUMTEXT NOT NULL,
                    `created_at` TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (`token`),
                    KEY `idx_quiz_sessions_student` (`student_id`, `created_at`),
                    CONSTRAINT `fk_quiz_sessions_student`
                        FOREIGN KEY (`student_id`) REFERENCES `students` (`student_id`) ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """
            )

            conn.commit()
            _MIGRATIONS_DONE = True
        except Exception:
            if conn:
                conn.rollback()
            raise
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    run_safe_migrations(force=True)
    print("Safe database migrations completed successfully.")
