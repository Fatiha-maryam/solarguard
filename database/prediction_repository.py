"""Save and read standalone AI predictions (CNN and SVM) in PostgreSQL.

Table: model_prediction_history (see database/model_prediction_history.sql).
These records are NOT linked to a farm, panel, or inspection.

Connection comes from database.dip_repository.get_connection(), the same one
the dashboard already uses.

Read functions return pandas DataFrames. Write functions return the new
prediction_id.
"""
import pandas as pd
from psycopg2.extras import Json

from database.dip_repository import get_connection

SVM_FEATURE_COUNT = 8116   # the table requires exactly this for SVM rows


def _insert(row):
    sql = """
        INSERT INTO model_prediction_history
            (image_name, model_name, predicted_class, confidence_pct,
             probabilities, decision_score, feature_count)
        VALUES (%(image_name)s, %(model_name)s, %(predicted_class)s, %(confidence_pct)s,
                %(probabilities)s, %(decision_score)s, %(feature_count)s)
        RETURNING prediction_id;
    """
    connection = get_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(sql, row)
            prediction_id = cursor.fetchone()[0]
        connection.commit()
        return prediction_id
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_cnn_prediction(image_name, predicted_class, confidence_pct, probabilities):
    """Save one CNN (6-class) prediction.

    confidence_pct : 0-100 (the CNN's probability for the predicted class, in percent)
    probabilities  : dict {class_name: probability}, e.g. the six class scores
    """
    confidence_pct = float(confidence_pct)
    if not 0 <= confidence_pct <= 100:
        raise ValueError("confidence_pct must be between 0 and 100")
    if not probabilities:
        raise ValueError("probabilities is required for CNN predictions")
    return _insert({
        "image_name": str(image_name),
        "model_name": "CNN",
        "predicted_class": str(predicted_class),
        "confidence_pct": confidence_pct,
        "probabilities": Json({str(k): float(v) for k, v in probabilities.items()}),
        "decision_score": None,
        "feature_count": None,
    })


def save_svm_prediction(image_name, predicted_class, decision_score,
                        feature_count=SVM_FEATURE_COUNT):
    """Save one SVM (binary Healthy / Defective) prediction.

    decision_score is the raw SVM score. It is not a probability or an accuracy."""
    return _insert({
        "image_name": str(image_name),
        "model_name": "SVM",
        "predicted_class": str(predicted_class),
        "confidence_pct": None,
        "probabilities": None,
        "decision_score": float(decision_score),
        "feature_count": int(feature_count),
    })


def _read(sql, params=None):
    connection = get_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
        return pd.DataFrame(rows, columns=columns)
    finally:
        connection.close()


def get_prediction_history(model_name=None, limit=100):
    """Latest predictions first. model_name: 'CNN', 'SVM', or None for both."""
    if model_name not in (None, "CNN", "SVM"):
        raise ValueError("model_name must be 'CNN', 'SVM', or None")
    return _read("""
        SELECT prediction_id, created_at, model_name, image_name, predicted_class,
               confidence_pct, decision_score, feature_count, probabilities
        FROM model_prediction_history
        WHERE (%(m)s IS NULL OR model_name = %(m)s)
        ORDER BY created_at DESC, prediction_id DESC
        LIMIT %(n)s;
    """, {"m": model_name, "n": int(limit)})


def get_model_prediction_counts():
    """One row per model: how many predictions, average CNN confidence, average SVM score."""
    return _read("""
        SELECT model_name,
               COUNT(*)                          AS predictions,
               ROUND(AVG(confidence_pct)::numeric, 2) AS avg_confidence_pct,
               ROUND(AVG(decision_score)::numeric, 3) AS avg_decision_score,
               MAX(created_at)                   AS last_prediction
        FROM model_prediction_history
        GROUP BY model_name
        ORDER BY model_name;
    """)


def get_class_distribution(model_name=None):
    """How often each class was predicted, per model, with its share in percent."""
    if model_name not in (None, "CNN", "SVM"):
        raise ValueError("model_name must be 'CNN', 'SVM', or None")
    return _read("""
        SELECT model_name, predicted_class, COUNT(*) AS predictions,
               ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY model_name), 1) AS share_pct
        FROM model_prediction_history
        WHERE (%(m)s IS NULL OR model_name = %(m)s)
        GROUP BY model_name, predicted_class
        ORDER BY model_name, predictions DESC;
    """, {"m": model_name})