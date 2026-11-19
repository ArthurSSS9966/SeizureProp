"""Regression coverage for the inventory used to justify repository cleanup."""
from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    'repository_auditor', Path(__file__).resolve().parents[1] / 'tools/audit_repository.py')
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class RepositoryAuditTests(unittest.TestCase):
    def test_real_import_styles_and_launchers_are_included_without_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                'src/seizureprop/models/__init__.py': '',
                'src/seizureprop/models/network.py': 'raise RuntimeError("do not import")\n',
                'src/seizureprop/models/client.py': 'from .network import Net\n',
                'tools/run.py': 'from seizureprop.models.network import Net\nimport helper\n',
                'tools/helper.py': 'VALUE = 1\n',
                'scripts/helper.py': 'VALUE = 2\n',
                'tests/ambiguous.py': 'import helper\n',
                'tools/launch.ps1': '& python tools/run.py\n',
            }
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding='utf-8')
            output = root / 'audit'
            with redirect_stdout(io.StringIO()):
                AUDIT.build(output, root)
            result = json.loads((output / 'repository_inventory.json').read_text())
            edges = {(row['from'], row['to']) for row in result['dependencies']}
            self.assertIn(('tools/run.py', 'src/seizureprop/models/network.py'), edges)
            self.assertIn(('src/seizureprop/models/client.py', 'src/seizureprop/models/network.py'), edges)
            self.assertIn(('tools/run.py', 'tools/helper.py'), edges)
            self.assertNotIn(('tools/run.py', 'scripts/helper.py'), edges)
            self.assertEqual(result['ambiguous_imports'][0]['from'], 'tests/ambiguous.py')
            self.assertEqual(result['powershell_launchers'][0]['python_script_mentions'], ['run.py'])
            self.assertEqual(result['summary']['groups']['research_tools']['files'], 2)
            receipt = (output / 'repository_inventory.json').read_bytes()
            with self.assertRaises(FileExistsError):
                AUDIT.build(output, root)
            self.assertEqual(receipt, (output / 'repository_inventory.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
