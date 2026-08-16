"""
Unit tests for extension-based language detection.
"""

import unittest
from nysi.codebase.languages import detect_language


class TestLanguages(unittest.TestCase):

    def test_detect_known_languages(self) -> None:
        self.assertEqual(detect_language("script.py"), "python")
        self.assertEqual(detect_language("app.js"), "javascript")
        self.assertEqual(detect_language("Component.tsx"), "tsx")
        self.assertEqual(detect_language("IndexController.php"), "php")
        self.assertEqual(detect_language("main.go"), "go")
        self.assertEqual(detect_language("lib.rs"), "rust")
        self.assertEqual(detect_language("index.blade.php"), "laravel_blade")

    def test_detect_unknown_language(self) -> None:
        self.assertEqual(detect_language("data.xyz"), "unknown")
        self.assertEqual(detect_language("file_without_ext"), "unknown")


if __name__ == "__main__":
    unittest.main()
