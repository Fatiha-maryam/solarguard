"""Read-only PostgreSQL access for the SolarGuard Streamlit dashboard."""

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
    }

    if table_name not in allowed_tables:
        raise ValueError(f"Table is not approved: {table_name}")

    result = read_query(f"SELECT COUNT(*) AS total FROM {table_name};")
    return int(result.iloc[0]["total"])
