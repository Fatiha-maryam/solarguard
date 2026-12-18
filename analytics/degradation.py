"""Spark job 2 -> table panel_degradation_daily
For every panel and day: the panel's average power, the power it SHOULD give
(baseline), and the gap in percent.

Baseline = the median performance (power per rated watt) of all panels in the
same farm on the same day, times this panel's rated watts. Sun and weather hit
every panel of a farm equally, so they cancel out and only real panel problems
show up. degradation_pct > 0 means the panel gives less than its farm peers."""
from pyspark.sql import functions as F

from spark_session import get_spark, read_table, write_table


def compute(panel, energy):
    p = panel.select("panel_id", "farm_id", F.col("rated_power_w").cast("double").alias("rated"))
    e = (energy.select("panel_id", "recorded_at", F.col("power_w").cast("double").alias("power_w"))
         .join(p, "panel_id")
         .withColumn("reading_date", F.to_date("recorded_at"))
         .withColumn("pr", F.col("power_w") / F.col("rated")))
    daily = (e.groupBy("panel_id", "farm_id", "reading_date", "rated")
             .agg(F.avg("power_w").alias("avg_power_w"), F.avg("pr").alias("pr_avg")))
    farm_day = (daily.groupBy("farm_id", "reading_date")
                .agg(F.percentile_approx("pr_avg", 0.5).alias("farm_pr")))
    out = (daily.join(farm_day, ["farm_id", "reading_date"])
           .withColumn("baseline", F.col("farm_pr") * F.col("rated"))
           .withColumn("degr", (F.col("baseline") - F.col("avg_power_w")) / F.col("baseline") * 100))
    return out.select("panel_id", "reading_date",
                      F.round("avg_power_w", 2).alias("avg_power_w"),
                      F.round("baseline", 2).alias("baseline_power_w"),
                      F.round("degr", 2).alias("degradation_pct"))


def run(spark):
    out = compute(read_table(spark, "solar_panel"), read_table(spark, "energy_reading"))
    write_table(out, "panel_degradation_daily")
    print("panel_degradation_daily rows:", out.count())


if __name__ == "__main__":
    run(get_spark("job2-degradation"))