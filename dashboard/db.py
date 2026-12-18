"""Read-only PostgreSQL access for the SolarGuard Streamlit dashboard."""

import json

import pandas as pd

from database.dip_repository import get_connection


def read_query(query, params=None):
    """Execute a read-only SQL query and return a DataFrame."""
    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute("SET TRANSACTION READ ONLY")
            cursor.execute(query, params)

            columns = [description[0] for description in cursor.description]
            rows = cursor.fetchall()

        return pd.DataFrame(rows, columns=columns)

    finally:
        connection.close()


def get_farms():
    return read_query("""
        SELECT farm_id, farm_name, city
        FROM solar_farm
        ORDER BY farm_id;
    """)


def get_panel_overview():
    return read_query("""
        SELECT *
        FROM mv_panel_overview
        ORDER BY farm_name, zone, panel_id;
    """)


def get_maintenance_alerts():
    return read_query("""
        SELECT *
        FROM v_maintenance_alerts;
    """)


def get_table_count(table_name):
    """Return a row count for an approved dashboard table."""
    allowed_tables = {
        "solar_farm",
        "solar_panel",
        "inspection",
        "defect",
        "maintenance",
        "energy_reading",
        "sensor_reading",
        "farm_defect_summary",
        "panel_degradation_daily",
        "defect_energy_impact",
        "maintenance_priority",
        "image_analysis",
        "model_prediction_history",
    }

    if table_name not in allowed_tables:
        raise ValueError(f"Table is not approved: {table_name}")

    result = read_query(f"SELECT COUNT(*) AS total FROM {table_name};")
    return int(result.iloc[0]["total"])

def save_prediction(
    image_name,
    model_name,
    predicted_class,
    confidence_pct=None,
    probabilities=None,
    decision_score=None,
    feature_count=None,
):
    """Save a CNN or SVM image prediction to PostgreSQL."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO model_prediction_history (
                    image_name,
                    model_name,
                    predicted_class,
                    confidence_pct,
                    probabilities,
                    decision_score,
                    feature_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING prediction_id;
                """,
                (
                    image_name,
                    model_name,
                    predicted_class,
                    confidence_pct,
                    json.dumps(probabilities) if probabilities is not None else None,
                    decision_score,
                    feature_count,
                ),
            )

            prediction_id = cursor.fetchone()[0]

        connection.commit()
        return prediction_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

def get_prediction_history(model_name=None, limit=100):
    """Retrieve the most recent saved image predictions."""
    if model_name not in (None, "CNN", "SVM"):
        raise ValueError("Invalid model name.")

    return read_query(
        """
        SELECT
            prediction_id,
            image_name,
            model_name,
            predicted_class,
            confidence_pct,
            decision_score,
            feature_count,
            created_at
        FROM model_prediction_history
        WHERE (%s IS NULL OR model_name = %s)
        ORDER BY created_at DESC
        LIMIT %s;
        """,
        (model_name, model_name, limit),
    )


def get_prediction_stats():
    """Return total prediction counts grouped by model."""
    return read_query(
        """
        SELECT
            model_name,
            COUNT(*) AS total_predictions
        FROM model_prediction_history
        GROUP BY model_name
        ORDER BY model_name;
        """
    )
