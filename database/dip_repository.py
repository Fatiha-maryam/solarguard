
import os
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor


def get_connection():
    """
    Create a PostgreSQL connection using the project's
    database environment variables.
    """

    return psycopg2.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "5433")),
        dbname=os.getenv("DB_NAME", "solarguard"),
        user=os.getenv("DB_USER", "fatiha_solar"),
        password=os.getenv("DB_PASSWORD"),
    )


def save_analysis(inspection_id, result, model_name="SVM"):
    """
    Save an actual DIP classification result for an inspection.

    Expected result format:
    {
        "prediction": 0 or 1,
        "label": "Healthy" or "Defective",
        "decision_score": float,
        "feature_count": 8116
    }
    """

    if not isinstance(inspection_id, int) or inspection_id <= 0:
        raise ValueError("inspection_id must be a positive integer.")

    prediction = int(result["prediction"])
    label = result["label"]
    decision_score = float(result["decision_score"])
    feature_count = int(result["feature_count"])

    if prediction not in (0, 1):
        raise ValueError("Prediction must be 0 or 1.")

    expected_label = "Healthy" if prediction == 0 else "Defective"

    if label != expected_label:
        raise ValueError("Prediction and label do not match.")

    if feature_count != 8116:
        raise ValueError("Expected exactly 8116 features.")

    query = """
        INSERT INTO image_analysis (
            inspection_id,
            prediction_label,
            prediction,
            decision_score,
            feature_count,
            model_name
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING analysis_id, inspection_id,
                  prediction_label, prediction,
                  decision_score, feature_count,
                  model_name, analyzed_at;
    """

    connection = get_connection()

    try:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                query,
                (
                    inspection_id,
                    label,
                    prediction,
                    decision_score,
                    feature_count,
                    model_name,
                ),
            )

            saved_record = cursor.fetchone()

        connection.commit()
        return dict(saved_record)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_analysis_by_inspection(inspection_id):
    """
    Retrieve all DIP analysis records for an inspection,
    newest first.
    """

    query = """
        SELECT
            analysis_id,
            inspection_id,
            prediction_label,
            prediction,
            decision_score,
            feature_count,
            model_name,
            analyzed_at
        FROM image_analysis
        WHERE inspection_id = %s
        ORDER BY analyzed_at DESC;
    """

    connection = get_connection()

    try:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, (inspection_id,))
            records = cursor.fetchall()

        return [dict(record) for record in records]

    finally:
        connection.close()
