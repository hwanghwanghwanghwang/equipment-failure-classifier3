import unittest
from pathlib import Path

from model import (
    DataValidationError,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    evaluation_counts,
    predict_frame,
    read_csv_path,
    train_and_evaluate,
    validate_feature_frame,
)

ROOT = Path(__file__).resolve().parent


class EquipmentModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training_data = read_csv_path(ROOT / "설비_학습용.csv")
        cls.trained = train_and_evaluate(cls.training_data)

    def test_training_uses_requested_features_and_split(self):
        self.assertEqual(self.trained.train_size, 6400)
        self.assertEqual(self.trained.test_size, 1600)
        self.assertEqual(
            list(self.trained.pipeline.named_steps["preprocessing"].feature_names_in_),
            FEATURE_COLUMNS,
        )
        classifier = self.trained.pipeline.named_steps["classifier"]
        self.assertEqual(classifier.max_depth, 4)
        self.assertEqual(classifier.min_samples_leaf, 20)
        self.assertEqual(classifier.class_weight, "balanced")
        self.assertEqual(classifier.random_state, 42)

    def test_prediction_is_classified_without_using_labels(self):
        prediction_data = self.training_data.iloc[:200].drop(columns=[TARGET_COLUMN])
        result = predict_frame(self.trained, prediction_data)
        self.assertEqual(len(result), 200)
        self.assertNotIn(TARGET_COLUMN, result.columns)
        self.assertIn("사례ID", result.columns)
        self.assertTrue(result["고장 클래스 모델 점수"].between(0, 1).all())
        expected = result["고장 클래스 모델 점수"].ge(0.5).map(
            {True: "고장으로 예측", False: "정상으로 예측"}
        )
        self.assertTrue(result["분류 결과"].equals(expected))

    def test_invalid_numeric_example_is_reported(self):
        invalid_data = self.training_data.iloc[:3].drop(columns=[TARGET_COLUMN]).copy()
        invalid_data["토크_Nm"] = invalid_data["토크_Nm"].astype(object)
        invalid_data.loc[invalid_data.index[0], "토크_Nm"] = "숫자오류"
        with self.assertRaisesRegex(DataValidationError, "토크_Nm"):
            predict_frame(self.trained, invalid_data)

    def test_missing_input_column_is_reported(self):
        incomplete = self.training_data[FEATURE_COLUMNS].drop(columns=["토크_Nm"])
        with self.assertRaisesRegex(DataValidationError, "토크_Nm"):
            validate_feature_frame(incomplete)

    def test_invalid_product_type_and_blank_numeric_are_reported(self):
        invalid_product = self.training_data[FEATURE_COLUMNS].iloc[[0]].copy()
        invalid_product.loc[invalid_product.index[0], "제품유형"] = "X"
        with self.assertRaisesRegex(DataValidationError, "제품유형"):
            validate_feature_frame(invalid_product)

        blank_numeric = self.training_data[FEATURE_COLUMNS].iloc[[0]].copy()
        blank_numeric["토크_Nm"] = blank_numeric["토크_Nm"].astype(object)
        blank_numeric.loc[blank_numeric.index[0], "토크_Nm"] = ""
        with self.assertRaisesRegex(DataValidationError, "토크_Nm"):
            validate_feature_frame(blank_numeric)

    def test_values_outside_training_range_are_flagged(self):
        row = self.training_data[FEATURE_COLUMNS].iloc[[0]].copy()
        minimum, _ = self.trained.numeric_ranges["대기온도_K"]
        row.loc[row.index[0], "대기온도_K"] = minimum - 1
        result = predict_frame(self.trained, row)
        self.assertIn("대기온도_K", result.loc[0, "학습 범위 벗어남"])

    def test_confusion_counts_report_misses_and_false_alarms(self):
        counts = evaluation_counts(self.trained.confusion)
        self.assertEqual(counts["missed_failures"], int(self.trained.confusion[1, 0]))
        self.assertEqual(counts["false_alarms"], int(self.trained.confusion[0, 1]))


if __name__ == "__main__":
    unittest.main()
