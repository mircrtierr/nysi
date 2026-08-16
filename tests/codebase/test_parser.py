"""
Unit tests for CodeParser AST extraction and syntax error fallback.
"""

import unittest
from nysi.codebase.parser import CodeParser


class TestParser(unittest.TestCase):

    def setUp(self) -> None:
        self.parser = CodeParser()

    def test_parse_python_classes_functions_methods_imports(self) -> None:
        code = (
            "import os\n"
            "from math import sqrt\n\n"
            "class Calculator:\n"
            "    '''Calculator class docstring.'''\n"
            "    def add(self, a: int, b: int) -> int:\n"
            "        '''Add two numbers.'''\n"
            "        return a + b\n\n"
            "def standalone_func(x):\n"
            "    return x * 2\n"
        )

        parsed = self.parser.parse_file(code, "calc.py", "python")
        self.assertFalse(parsed.has_errors)
        self.assertIn("os", parsed.imports)
        self.assertIn("math.sqrt", parsed.imports)

        sym_names = [s.name for s in parsed.symbols]
        self.assertIn("Calculator", sym_names)
        self.assertIn("add", sym_names)
        self.assertIn("standalone_func", sym_names)

        method_sym = next(s for s in parsed.symbols if s.name == "add")
        self.assertEqual(method_sym.symbol_type, "method")
        self.assertEqual(method_sym.parent, "Calculator")
        self.assertIn("Add two numbers", method_sym.docstring)

    def test_syntax_error_resilience(self) -> None:
        invalid_code = "def broken_func(:\n    pass"
        parsed = self.parser.parse_file(invalid_code, "bad.py", "python")

        self.assertTrue(parsed.has_errors)
        self.assertIsNotNone(parsed.error_message)
        self.assertEqual(len(parsed.symbols), 0)


if __name__ == "__main__":
    unittest.main()
