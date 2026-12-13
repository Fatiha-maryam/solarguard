"""Run all four Spark jobs in the right order:
    python analytics/run_all.py
Needs: DB_PASSWORD set, Docker database running."""
import degradation
import energy_impact
import farm_defects
import maintenance_priority
from spark_session import get_spark

spark = get_spark("SolarGuard-all-jobs")
farm_defects.run(spark)           # job 1
degradation.run(spark)            # job 2 (jobs 3 and 4 read its output)
energy_impact.run(spark)          # job 3
maintenance_priority.run(spark)   # job 4
spark.stop()
print("All Spark jobs finished.")