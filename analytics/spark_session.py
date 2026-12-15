"""
Shared Spark helpers for SolarGuard analytics jobs.

Connection settings come from environment variables (defaults in brackets):
    DB_HOST [127.0.0.1]  DB_PORT [5433]  DB_NAME [solarguard]
    DB_USER [fatiha_solar]  DB_PASSWORD [required]

The PostgreSQL JDBC driver must already be available in PySpark's jars folder.
Download postgresql-42.7.4.jar and copy it into that folder before running.
Alternatively, set SPARK_JDBC_JAR to the full path of the JAR file.
"""
import os

from pyspark.sql import SparkSession

JDBC_PACKAGE = os.getenv("SPARK_JDBC_PACKAGE", "")


def get_spark(app_name="SolarGuard"):
    builder = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")                      # run on this laptop, no cluster
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")   # our data is small
        .config("spark.ui.showConsoleProgress", "false")
    )
    jar = os.getenv("SPARK_JDBC_JAR")
    if jar:
        builder = builder.config("spark.driver.extraClassPath", jar)
    elif JDBC_PACKAGE:
        builder = builder.config("spark.jars.packages", JDBC_PACKAGE)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _jdbc_url():
    host = os.getenv("DB_HOST", "127.0.0.1")
    port = os.getenv("DB_PORT", "5433")
    name = os.getenv("DB_NAME", "solarguard")
    return f"jdbc:postgresql://{host}:{port}/{name}"


def _props():
    password = os.getenv("DB_PASSWORD")
    if not password:
        raise SystemExit("Set DB_PASSWORD first:  $env:DB_PASSWORD = \"your_password\"")
    return {
        "user": os.getenv("DB_USER", "fatiha_solar"),
        "password": password,
        "driver": "org.postgresql.Driver",
    }


def read_table(spark, table):
    """Read a Postgres table (or a '(SELECT ...) AS t' query) as a Spark DataFrame."""
    return spark.read.jdbc(url=_jdbc_url(), table=table, properties=_props())


def write_table(df, table):
    """Replace the CONTENTS of an existing table.
    truncate=true keeps the table and its column types, instead of dropping it."""
    (df.write
       .format("jdbc")
       .option("url", _jdbc_url())
       .option("dbtable", table)
       .option("user", _props()["user"])
       .option("password", _props()["password"])
       .option("driver", "org.postgresql.Driver")
       .option("truncate", "true")
       .mode("overwrite")
       .save())