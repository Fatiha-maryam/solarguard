"""Spark job 4 -> table maintenance_priority   (run AFTER degradation.py)
A ranked list of panels that need attention.

priority_score (0-100) = severity points * 20   (High=3, Medium=2, Low=1, none=0)
                       + min(max(degradation_pct, 0), 20) * 2
  where degradation_pct is the panel's average over its last 14 days.
Levels: >= 75 Critical, >= 50 High, >= 30 Medium, otherwise Low.
A panel is listed if it has a real defect or is at least 5% below its farm peers."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import severity_num
from spark_session import get_spark, read_table, write_table


def compute(panel, inspection, defect, degr):
    # worst defect of each panel's latest inspection (a 'none' row means no defect)
    w = Window.partitionBy("panel_id").orderBy(
        F.col("inspected_at").desc(),
        F.coalesce(F.when(F.col("defect_type") != "none", severity_num(F.col("severity"))), F.lit(0)).desc(),
        F.col("area_px").desc())
    latest = (defect.join(inspection.select("inspection_id", "panel_id", "inspected_at"), "inspection_id")
              .withColumn("rn", F.row_number().over(w)).filter("rn = 1")
              .select("panel_id",
                      F.when(F.col("defect_type") == "none", F.lit("None")).otherwise(F.col("severity")).alias("latest_severity"),
                      F.when(F.col("defect_type") == "none", F.lit(0)).otherwise(severity_num(F.col("severity"))).alias("sev_pts")))

    last_date = degr.groupBy("panel_id").agg(F.max("reading_date").alias("last_date"))
    recent = (degr.join(last_date, "panel_id")
              .filter(F.col("reading_date") > F.date_sub("last_date", 14))
              .groupBy("panel_id")
              .agg(F.avg(F.col("degradation_pct").cast("double")).alias("degradation_pct")))

    df = (latest.join(recent, "panel_id", "left")
          .join(panel.select("panel_id", "farm_id"), "panel_id")
          .withColumn("degradation_pct", F.coalesce("degradation_pct", F.lit(0.0)))
          .filter((F.col("sev_pts") > 0) | (F.col("degradation_pct") >= 5))
          .withColumn("score", F.col("sev_pts") * 20
                      + F.least(F.greatest(F.col("degradation_pct"), F.lit(0.0)), F.lit(20.0)) * 2))
    df = df.withColumn("priority_level",
                       F.when(F.col("score") >= 75, "Critical")
                        .when(F.col("score") >= 50, "High")
                        .when(F.col("score") >= 30, "Medium")
                        .otherwise("Low"))
    return df.select("panel_id", "farm_id", "latest_severity",
                     F.round("degradation_pct", 2).alias("degradation_pct"),
                     F.round("score", 2).alias("priority_score"),
                     "priority_level",
                     F.current_timestamp().alias("generated_at")).orderBy(F.col("priority_score").desc())


def run(spark):
    out = compute(read_table(spark, "solar_panel"),
                  read_table(spark, "inspection"),
                  read_table(spark, "defect"),
                  read_table(spark, "panel_degradation_daily"))
    write_table(out, "maintenance_priority")
    print("maintenance_priority rows:", out.count())


if __name__ == "__main__":
    run(get_spark("job4-priority"))