# Spark data engineering upgrade (draft lab)

The Streamlit dashboard remains unchanged. This optional pipeline processes the
existing public Volve CSV using explicit types, data-quality checks, duplicate
detection, derived metrics and monthly aggregation. Invalid rows are quarantined;
output is Parquet and existing folders cannot be overwritten.

## Run locally
From the repository root with Java 17 and Python 3.11:
```bash
python -m pip install pyspark==3.5.5
python -m unittest discover -s data_engineering -p 'test_*.py' -v
python -m data_engineering.volve_pipeline --output volve_spark_output
```
The existing clean CSV contains 298 rows. The expected validation result is 298
valid rows, no rejected rows. Tests must pass before claiming this result.

## Databricks Free Edition (manual lab)
Create a Free Edition workspace, not a paid trial. Import this repository into
a workspace Git folder. Upload cleaned_vannvakt_data.csv into a Unity Catalog
volume and obtain its /Volumes/... path. Open a Python notebook in the repository
root and run (replace the path with your actual uploaded CSV):
```python
from data_engineering.volve_pipeline import read_volve, validate, field_monthly
valid, rejected = validate(read_volve(spark, "/Volumes/<catalog>/<schema>/<volume>/cleaned_vannvakt_data.csv"))
display(valid)
display(rejected)
valid.createOrReplaceTempView("volve_well_month")
display(spark.sql("SELECT well, AVG(water_cut) AS mean_water_cut FROM volve_well_month GROUP BY well ORDER BY mean_water_cut DESC"))
display(field_monthly(valid))
```
Record counts, output previews, and a screenshot of successful notebook cells.
Do not claim Databricks execution until those cells actually run. No Azure
Synapse deployment is part of this lab.
