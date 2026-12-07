"""File-name format and first-run configuration regression tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import shutil
from footage_tool import library, project, settings

class NamingTests(unittest.TestCase):
    def setUp(self):
        self.info = {"file":"IMG_1502.MOV", "created":"2026-10-24T11:26:00",
                     "camera":"Pixel 8"}

    def test_default_name(self):
        self.assertEqual(library._new_name(self.info, "collecting the 300mm pipe"),
                         "Collecting the 300mm pipe - 2026-10-24 1126 - IMG_1502")

    def test_order_and_missing(self):
        self.assertEqual(library._new_name(self.info, "cutting: pipe", ["camera","original","ai"]),
                         "Pixel 8 - IMG_1502 - Cutting pipe")
        self.assertEqual(library._new_name({"file":"clip.mp4"}, "Demo", ["date","camera","original"]),
                         "clip")

    def test_cap_shortens_only_ai(self):
        stem = library._new_name(self.info, "a" * 300, ["original","ai","camera"])
        self.assertTrue(stem.startswith("IMG_1502 - "))
        self.assertTrue(stem.endswith(" - Pixel 8"))
        self.assertLessEqual(len(stem + ".MOV"), 120)

    def test_windows_safe_reserved_name(self):
        self.assertEqual(library._new_name(self.info, 'CON', ["ai"]), "_CON")

    def test_reject_invalid_parts(self):
        for value in ([], ["ai","ai"], ["unknown"], "ai", [5]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                library.clean_parts(value)

    def test_first_run_and_settings_save(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copy2(project.ROOT / "config.example.toml", root / "config.example.toml")
            with patch.object(project, "ROOT", root), patch.object(settings, "ROOT", root):
                self.assertFalse(project.load_config()["library"]["rename_clips"])
                settings.save({"library.name_parts":["original","ai"], "library.rename_clips":True})
                self.assertEqual(project.load_config()["library"]["name_parts"], ["original","ai"])
                self.assertTrue(project.load_config()["library"]["rename_clips"])
                with self.assertRaises(ValueError):
                    settings.save({"library.name_parts":[]})
                self.assertEqual(project.load_config()["library"]["name_parts"], ["original","ai"])

if __name__ == "__main__":
    unittest.main()
