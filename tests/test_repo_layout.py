import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestRepoLayout(unittest.TestCase):
    def test_expected_files_exist(self):
        for name in ['Bare_minimum.py', 'README.md', 'LICENSE', 'requirements.txt']:
            self.assertTrue((ROOT / name).exists(), f'Missing {name}')
