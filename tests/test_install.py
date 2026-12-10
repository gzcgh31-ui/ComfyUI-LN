import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_install_module():
    spec = importlib.util.spec_from_file_location("ln_install", ROOT / "install.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


install = _load_install_module()


class HasFontTests(unittest.TestCase):
    def test_missing_dir_has_no_font(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(install._has_font(Path(tmp) / "fonts"))

    def test_empty_dir_has_no_font(self):
        with tempfile.TemporaryDirectory() as tmp:
            fonts = Path(tmp) / "fonts"
            fonts.mkdir()
            (fonts / "README.md").write_text("x", encoding="utf-8")
            self.assertFalse(install._has_font(fonts))

    def test_any_font_file_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            fonts = Path(tmp) / "fonts"
            fonts.mkdir()
            (fonts / "我的字体.TTF").write_bytes(b"font-data")
            self.assertTrue(install._has_font(fonts))

    def test_empty_font_file_does_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            fonts = Path(tmp) / "fonts"
            fonts.mkdir()
            (fonts / "思源黑体-常规.otf").write_bytes(b"")
            self.assertFalse(install._has_font(fonts))


class DownloadSkipTests(unittest.TestCase):
    def test_existing_destination_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "model.dat"
            destination.write_bytes(b"already here")
            # URL 不可达也应直接跳过（不发请求）
            self.assertTrue(install._download(("http://127.0.0.1:9/x",), destination))
            self.assertEqual(destination.read_bytes(), b"already here")



    def test_mediapipe_model_url_and_skip(self):
        self.assertTrue(install.MP_MODEL_URLS[0].endswith("face_landmarker.task"))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "face_landmarker.task"
            dest.write_bytes(b"x" * 10)
            self.assertTrue(install._download(install.MP_MODEL_URLS, dest))

if __name__ == "__main__":
    unittest.main()
