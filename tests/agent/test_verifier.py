"""
Unit tests for Verifier stack trace parsing and failure analysis.
"""

import unittest
from nysi.agent.verifier import TestResult, Verifier


class TestVerifier(unittest.TestCase):

    def test_analyze_python_stack_trace_failure(self) -> None:
        stdout = "EE"
        stderr = (
            "======================================================================\n"
            "ERROR: test_add (test_calc.TestCalc)\n"
            "----------------------------------------------------------------------\n"
            "Traceback (most recent call last):\n"
            '  File "src/calculator.py", line 12, in add\n'
            "NameError: name 'calculate_total' is not defined\n"
        )

        res = TestResult(
            command="python -m unittest",
            passed=False,
            exit_code=1,
            stdout=stdout,
            stderr=stderr,
        )

        verifier = Verifier()
        failure = verifier.analyze_failure(res)

        self.assertEqual(failure.error_type, "NameError")
        self.assertEqual(failure.probable_file, "src/calculator.py")
        self.assertEqual(failure.probable_line, 12)
        self.assertIn("NameError", failure.target_query)


if __name__ == "__main__":
    unittest.main()
