"""
Tests for NYSI Project Foundation using Python standard library unittest.
"""

import io
import sys
import unittest

from nysi import __version__, get_status
from nysi.cli import main


class TestFoundation(unittest.TestCase):

    def test_package_metadata(self):
        """Verify version and status reporting."""
        self.assertEqual(__version__, "0.1.0")
        status = get_status()
        self.assertEqual(status["name"], "nysi")
        self.assertEqual(status["status"], "operational")
        self.assertEqual(status["phase"], "0 - Project Foundation")

    def test_cli_entrypoint(self):
        """Verify CLI entrypoint returns exit code 0 and prints verification text."""
        captured_output = io.StringIO()
        stdout_backup = sys.stdout
        try:
            sys.stdout = captured_output
            exit_code = main()
        finally:
            sys.stdout = stdout_backup

        self.assertEqual(exit_code, 0)
        output_text = captured_output.getvalue()
        self.assertIn("NYSI - AI System Foundation", output_text)
        self.assertIn("Foundation verified successfully.", output_text)


if __name__ == "__main__":
    unittest.main()
