import py_compile
import unittest
from pathlib import Path

from Main_Program.wordlist import MyWordlist

ROOT = Path(__file__).resolve().parent.parent


class TestPythonSyntax(unittest.TestCase):
    def test_bare_minimum_compiles(self):
        py_compile.compile(str(ROOT / 'Bare_minimum.py'), doraise=True)

    def test_main_program_modules_compile(self):
        for py_file in sorted((ROOT / 'Main_Program').glob('*.py')):
            with self.subTest(file=py_file.name):
                py_compile.compile(str(py_file), doraise=True)


class TestWordlist(unittest.TestCase):
    def test_get_prompt_respects_count_bounds(self):
        wl = MyWordlist()
        self.assertEqual(wl.get_prompt(0), '')
        self.assertEqual(len(wl.get_prompt(3).split(', ')), 3)
        self.assertEqual(len(wl.get_prompt(999).split(', ')), len(wl.wordlist))

