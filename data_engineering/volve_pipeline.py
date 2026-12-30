"""VannVakt Volve batch validation and transformation (Apache Spark).
No external services or API credentials required. Input: the existing cleaned CSV.
"""
from pyspark.sql import functions as F, types as T
import argparse

SCHEMA = T.StructType([
    T.StructField("Date", T.StringType()), T.StructField("Wellbore name", T.StringType()),
    T.StructField("Year", T.IntegerType()), T.StructField("Month", T.IntegerType()),
    *[T.StructField(n, T.DoubleType()) for n in ("Oil", "Gas", "Water", "On Stream", "Water_Cut")],
])
NUMERIC = ["oil", "gas", "water", "on_stream_hours", "water_cut_reported"]

def read_volve(spark, path):
    return (spark.read.option("header", True).option("mode", "PERMISSIVE")
            .schema(SCHEMA).csv(path)
            .toDF("date_text", "well", "year", "month", *NUMERIC))

def validate(raw):
    from pyspark.sql.window import Window
    df = (raw.withColumn("well", F.trim("well"))
          .withColumn("date", F.expr("try_cast(date_text as date)"))
          .withColumn("key_count", F.count("*").over(Window.partitionBy("date", "well"))))
    invalid = F.col("date").isNull() | F.col("well").isNull() | (F.col("well") == "")
    invalid = invalid | F.col("year").isNull() | F.col("month").isNull()
    invalid = invalid | (F.year("date") != F.col("year")) | (F.month("date") != F.col("month"))
    for name in NUMERIC:
        c = F.col(name)
        invalid = invalid | c.isNull() | F.isnan(c) | (F.abs(c) == float("inf")) | (c < 0)
    invalid = invalid | (F.col("water_cut_reported") > 1)
    total = F.col("oil") + F.col("water")
    df = df.withColumn("water_cut", F.when(total > 0, F.col("water") / total))
    df = df.withColumn("quality_reason",
        F.when(invalid, F.lit("invalid_or_missing_input"))
         .when(F.col("key_count") > 1, F.lit("duplicate_well_date"))
         .when(total <= 0, F.lit("zero_liquid_volume"))
         .when(F.abs(F.col("water_cut") - F.col("water_cut_reported")) > 1e-6,
               F.lit("water_cut_mismatch")))
    rejected = df.where(F.col("quality_reason").isNotNull())
    valid = (df.where(F.col("quality_reason").isNull())
             .withColumn("oil_per_operating_day", F.when(F.col("on_stream_hours") > 0,
                        F.col("oil") * 24 / F.col("on_stream_hours")))
             .drop("quality_reason", "key_count", "date_text"))
    return valid, rejected

def field_monthly(valid):
    return (valid.groupBy("year", "month")
            .agg(F.countDistinct("well").alias("wells"), F.sum("oil").alias("oil"),
                 F.sum("water").alias("water"), F.sum("gas").alias("gas"))
            .withColumn("field_water_cut", F.col("water") / (F.col("oil") + F.col("water"))))

def main():
    from pyspark.sql import SparkSession
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="cleaned_vannvakt_data.csv")
    parser.add_argument("--output", required=True, help="New output folder; never overwrite existing data")
    args = parser.parse_args()
    spark = SparkSession.builder.master("local[2]").appName("VannVakt").getOrCreate()
    try:
        valid, rejected = validate(read_volve(spark, args.input))
        print({"valid": valid.count(), "rejected": rejected.count()})
        valid.write.mode("errorifexists").parquet(args.output + "/well_month")
        rejected.write.mode("errorifexists").parquet(args.output + "/rejected")
        field_monthly(valid).write.mode("errorifexists").parquet(args.output + "/field_month")
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
