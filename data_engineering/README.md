# Spark data engineering lab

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
valid rows, no rejected rows. The CI pipeline tests and the independent Databricks run confirmed this result.

## Databricks Free Edition (manual lab)
Create a Free Edition workspace, not a paid trial. Import this repository into
a workspace Git folder. Upload cleaned_vannvakt_data.csv into a Unity Catalog
volume and obtain its /Volumes/... path. Open `data_engineering/volve_databricks.ipynb`, set the `input_csv` widget to the uploaded CSV path, and run all cells on serverless compute. Alternatively, the core notebook logic is:
```python
from data_engineering.volve_pipeline import read_volve, validate, field_monthly
valid, rejected = validate(read_volve(spark, "/Volumes/<catalog>/<schema>/<volume>/cleaned_vannvakt_data.csv"))
display(valid)
display(rejected)
valid.createOrReplaceTempView("volve_well_month")
display(spark.sql("SELECT well, AVG(water_cut) AS mean_water_cut FROM volve_well_month GROUP BY well ORDER BY mean_water_cut DESC"))
display(field_monthly(valid))
```
## Validation record — 30 December 2026

The project owner executed all notebook cells in Databricks Free Edition on serverless compute using the repository CSV in a Unity Catalog managed volume. The supplied screenshots show the following results:

| Check | Result |
| --- | ---: |
| Input rows | 298 |
| Valid rows | 298 |
| Rejected rows | 0 |
| Distinct wells | 6 |
| Monthly field aggregates | 104 |

The notebook printed `Quality checks passed for the repository Volve snapshot.`
The [GitHub Actions Spark workflow](https://github.com/Anuri-ops/VannVakt/actions/runs/52755401259) also passed the automated tests and pipeline execution. This is a validated portfolio lab on the repository snapshot, not an enterprise deployment or proof of general data quality. No Azure Synapse deployment is part of this lab.
