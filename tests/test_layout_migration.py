"""Checkpoint moves preserve content, refuse collisions and stay inside the root."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.migrate_checkpoints import inside, migrate


class MigrationChecks(unittest.TestCase):
    def test_preview_move_hash_and_idempotence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = root / 'approach_a/consistency_colab/model.pt'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'unchanged weights')
            cpu = root / 'approach_a/temporal_scale_local/environment.json'
            cpu.parent.mkdir(parents=True)
            cpu.write_text('{"device":"cpu"}')
            migrate(root)
            self.assertTrue(old.exists())
            migrate(root, apply=True)
            new = root / 'reference/crop_consistency/model.pt'
            self.assertEqual(new.read_bytes(), b'unchanged weights')
            journal = root / '_maintenance/layout_migration.json'
            state = journal.read_bytes()
            record = json.loads(state)['files'][0]
            self.assertEqual(record['sha256'], hashlib.sha256(new.read_bytes()).hexdigest())
            self.assertFalse(cpu.parent.exists())
            migrate(root, apply=True)
            self.assertEqual(journal.read_bytes(), state)

    def test_collision_extra_cpu_artifact_and_escape_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = root / 'approach_a/consistency_colab/model.pt'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'weights')
            new = root / 'reference/crop_consistency'
            new.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                migrate(root, apply=True)
            self.assertEqual(old.read_bytes(), b'weights')
            cpu = root / 'approach_a/temporal_scale_local/model.pt'
            cpu.parent.mkdir(parents=True)
            cpu.write_bytes(b'not disposable')
            with self.assertRaises(ValueError):
                migrate(root, apply=True)
            with self.assertRaises(ValueError):
                inside(root, '../outside')
            self.assertTrue(cpu.exists())


if __name__ == '__main__':
    unittest.main()
