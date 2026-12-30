import unittest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from data_engineering.volve_pipeline import read_volve, validate, field_monthly

class VolvePipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (SparkSession.builder.master("local[2]").appName("volve-tests")
                     .config("spark.ui.enabled", "false").getOrCreate())
        cls.raw = read_volve(cls.spark, "cleaned_vannvakt_data.csv")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_existing_dataset(self):
        valid, rejected = validate(self.raw)
        self.assertEqual(self.raw.count(), 298)
        self.assertEqual(valid.count(), 298)
        self.assertEqual(rejected.count(), 0)
        self.assertEqual(valid.select("well").distinct().count(), 6)

    def test_duplicate_and_negative_rejected(self):
        sample = self.raw.limit(1)
        broken = sample.withColumn("oil", F.lit(-1.0))
        valid, rejected = validate(sample.unionByName(sample).unionByName(broken))
        self.assertEqual(valid.count(), 0)
        self.assertEqual(rejected.count(), 3)
        self.assertEqual({r.quality_reason for r in rejected.select("quality_reason").collect()},
                         {"duplicate_well_date", "invalid_or_missing_input"})

    def test_aggregate_conserves_oil_and_water(self):
        valid, _ = validate(self.raw)
        monthly = field_monthly(valid)
        for column in ("oil", "water"):
            expected = valid.agg(F.sum(column)).first()[0]
            actual = monthly.agg(F.sum(column)).first()[0]
            self.assertAlmostEqual(expected, actual, places=5)
        self.assertEqual(monthly.where((F.col("field_water_cut") < 0) |
                                       (F.col("field_water_cut") > 1)).count(), 0)

if __name__ == "__main__":
    unittest.main()
