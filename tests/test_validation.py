import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation import SUPPORTED_MODELS, output_dimensions, resolve_size, validate_background, validate_prompt, validate_quality


class ValidationTests(unittest.TestCase):
    def test_custom_resolution(self):
        self.assertEqual(resolve_size("gpt-image-2", "Custom", 1024, 1536), "1024x1536")

    def test_output_dimensions(self):
        self.assertIsNone(output_dimensions("auto"))
        self.assertEqual(output_dimensions("2048x1152"), (2048, 1152))

    def test_output_dimensions_rejects_invalid_value(self):
        with self.assertRaises(ValueError):
            output_dimensions("Custom")

    def test_custom_resolution_must_be_multiple_of_16(self):
        with self.assertRaises(ValueError):
            resolve_size("gpt-image-2", "Custom", 1025, 1536)

    def test_custom_resolution_ratio(self):
        with self.assertRaises(ValueError):
            resolve_size("gpt-image-2", "Custom", 1024, 3840)

    def test_new_models_support_extended_and_custom_sizes(self):
        for model in ("gpt-image-2.5-flare", "gpt-image-2.5-sunburst"):
            with self.subTest(model=model):
                self.assertEqual(resolve_size(model, "2048x2048", 1024, 1024), "2048x2048")
                self.assertEqual(resolve_size(model, "Custom", 1536, 1024), "1536x1024")
                with self.assertRaises(ValueError):
                    resolve_size(model, "Custom", 1025, 1536)
                with self.assertRaises(ValueError):
                    resolve_size(model, "Custom", 1024, 3840)

    def test_background(self):
        with self.assertRaises(ValueError):
            validate_background("gpt-image-2", "transparent")
        for model in ("gpt-image-2.5-flare", "gpt-image-2.5-sunburst"):
            validate_background(model, "transparent")

    def test_model_quality_options(self):
        for model in SUPPORTED_MODELS:
            for quality in ("low", "medium", "high"):
                validate_quality(model, quality)
            for quality in ("xhigh", "max"):
                with self.subTest(model=model, quality=quality):
                    if model == "gpt-image-2":
                        with self.assertRaises(ValueError):
                            validate_quality(model, quality)
                    else:
                        validate_quality(model, quality)

    def test_removed_model_is_rejected(self):
        for model in ("gpt-image-1", "gpt-image-1.5"):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    resolve_size(model, "auto", 1024, 1024)

    def test_prompt(self):
        with self.assertRaises(ValueError):
            validate_prompt("   ")

    def test_custom_resolution_accepts_integer_float(self):
        self.assertEqual(resolve_size("gpt-image-2", "Custom", 1024.0, 1536.0), "1024x1536")

    def test_custom_resolution_rejects_fractional_float(self):
        with self.assertRaisesRegex(ValueError, "必须是整数"):
            resolve_size("gpt-image-2", "Custom", 1024.5, 1536)

    def test_custom_resolution_non_positive_reports_size_not_multiple(self):
        with self.assertRaisesRegex(ValueError, "必须大于 0"):
            resolve_size("gpt-image-2", "Custom", -100, 1024)
        with self.assertRaisesRegex(ValueError, "必须大于 0"):
            resolve_size("gpt-image-2", "Custom", 0, 1024)


if __name__ == "__main__":
    unittest.main()
