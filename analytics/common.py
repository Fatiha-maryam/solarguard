"""Small helpers shared by the Spark jobs."""
from pyspark.sql import functions as F


def severity_num(col):
    """Severity text -> number: Low=1, Medium=2, High=3 (anything else is null)."""
    return F.when(col == "High", 3).when(col == "Medium", 2).when(col == "Low", 1)