"""Spark job 3 -> table defect_energy_impact   (run AFTER degradation.py)
For each panel with a real defect: its power in the first WINDOW_DAYS of history
('before') versus the last WINDOW_DAYS up to its inspection ('after'), and the
estimated loss in percent.

The loss is computed from the performance compared with farm peers
(power_w / baseline_power_w), so weather cancels out. It is an ESTIMATE of the
link between a defect and lower power, not proof that the defect caused it."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import severity_num
from spark_session import get_spark, read_table, write_table

WINDOW_DAYS = 21


def compute(degr, inspection, defect, window_days=WINDOW_DAYS):
    # latest inspection with a real defect, per panel (largest defect first)
    w = Window.partitionBy("panel_id").orderBy(F.col("inspected_at").desc(), F.col("area_px").desc())
    latest = (defect.filter(F.col("defect_type") != "none")
              .join(inspection.select("inspection_id", "panel_id", "inspected_at"), "inspection_id")
              .withColumn("rn", F.row_number().over(w)).filter("rn = 1")
              .select("panel_id", "defect_type", F.to_date("inspected_at").alias("inspection_date")))

    d = (degr.join(latest, "panel_id")
         .withColumn("first_date", F.min("reading_date").over(Window.partitionBy("panel_id")))
         .withColumn("rel", F.col("avg_power_w").cast("double") / F.col("baseline_power_w").cast("double"))
         .withColumn("is_before", F.col("reading_date") < F.date_add("first_date", window_days))
         .withColumn("is_after", (F.col("reading_date") > F.date_sub("inspection_date", window_days))
                                  & (F.col("reading_date") <= F.col("inspection_date"))))

    out = (d.groupBy("panel_id", "defect_type", "inspection_date")
           .agg(F.avg(F.when(F.col("is_before"), F.col("avg_power_w").cast("double"))).alias("b_w"),
                F.avg(F.when(F.col("is_after"), F.col("avg_power_w").cast("double"))).alias("a_w"),
                F.avg(F.when(F.col("is_before"), F.col("rel"))).alias("b_rel"),
                F.avg(F.when(F.col("is_after"), F.col("rel"))).alias("a_rel"))
           .filter(F.col("b_rel").isNotNull() & F.col("a_rel").isNotNull())
           .withColumn("loss", (1 - F.col("a_rel") / F.col("b_rel")) * 100))
    return out.select("panel_id", "defect_type", "inspection_date",
                      F.round("b_w", 2).alias("avg_power_before_w"),
                      F.round("a_w", 2).alias("avg_power_after_w"),
                      F.round("loss", 2).alias("estimated_loss_pct"))


def run(spark):
    out = compute(read_table(spark, "panel_degradation_daily"),
                  read_table(spark, "inspection"),
                  read_table(spark, "defect"))
    write_table(out, "defect_energy_impact")
    print("defect_energy_impact rows:", out.count())


if __name__ == "__main__":
    run(get_spark("job3-energy-impact"))