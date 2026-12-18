"""Run this first to check Java, PySpark and the database connection work.
    python analytics/test_spark_connection.py
"""
from spark_session import get_spark, read_table

spark = get_spark("SolarGuard-test")
print("Spark version:", spark.version)

panels = read_table(spark, "solar_panel")
print("Panels in database:", panels.count())
panels.groupBy("farm_id", "zone").count().orderBy("farm_id", "zone").show()

spark.stop()
print("Spark and database connection OK")