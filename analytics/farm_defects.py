"""Spark job 1 -> table farm_defect_summary
How many defects of each type are in each farm zone, how many panels are
affected, and how severe they are on average (Low=1, Medium=2, High=3)."""
from pyspark.sql import functions as F

from common import severity_num
from spark_session import get_spark, read_table, write_table


def compute(panel, inspection, defect):
    real = (defect.filter(F.col("defect_type") != "none")
            .join(inspection.select("inspection_id", "panel_id"), "inspection_id")
            .join(panel.select("panel_id", "farm_id", "zone"), "panel_id"))
    return (real.groupBy("farm_id", "zone", "defect_type")
            .agg(F.count("*").cast("int").alias("defect_count"),
                 F.countDistinct("panel_id").cast("int").alias("affected_panels"),
                 F.round(F.avg(severity_num(F.col("severity"))), 2).alias("avg_severity"))
            .orderBy("farm_id", "zone", "defect_type"))


def run(spark):
    out = compute(read_table(spark, "solar_panel"),
                  read_table(spark, "inspection"),
                  read_table(spark, "defect"))
    write_table(out, "farm_defect_summary")
    print("farm_defect_summary rows:", out.count())


if __name__ == "__main__":
    run(get_spark("job1-farm-defects"))