import py_compile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestPythonSyntax(unittest.TestCase):
    def test_bare_minimum_compiles(self):
        py_compile.compile(str(ROOT / 'Bare_minimum.py'), doraise=True)
