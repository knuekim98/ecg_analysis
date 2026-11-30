"""Verify transfer contents and command dispatch without a remote connection."""
import subprocess
import tarfile
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import start_vast


class VastLauncherChecks(unittest.TestCase):
    def test_archive_contains_only_the_five_required_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in start_vast.FILES:
                path = root / 'data' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            (root / 'data/cache/not_needed.pt').write_bytes(b'not uploaded')
            archive = root / 'input.tar'
            with patch.object(start_vast, 'ROOT', root):
                start_vast.pack_data(archive)
            self.assertEqual(archive.read_bytes()[:2], b'\x1f\x8b')
            with tarfile.open(archive) as packed:
                self.assertEqual(packed.getnames(), list(start_vast.FILES))
                for member in packed:
                    self.assertTrue(member.isfile())
                    self.assertEqual(packed.extractfile(member).read(), member.name.encode())

    def test_dispatch_preserves_identity_port_and_linux_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tools').mkdir()
            (root / 'tools/run_vast.sh').write_bytes(b'#!/bin/bash\r\necho test\r\n')
            key = root / 'private key'
            key.touch()
            calls = []
            def run(command, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0)
            argv = ['start_vast.py', '--port', '2222', '--identity', str(key)]
            with patch.object(start_vast, 'ROOT', root), patch('sys.argv', argv), \
                 patch.object(start_vast, 'pack_data') as pack, \
                 patch.object(start_vast.subprocess, 'run', side_effect=run), \
                 patch.object(start_vast.subprocess, 'check_output', return_value='a' * 40):
                start_vast.main()
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0][0], 'ssh')
            self.assertIn('. /venv/main/bin/activate', calls[0][-1])
            self.assertIn('torch.cuda.is_available()', calls[0][-1])
            self.assertEqual(calls[2][0], 'scp')
            self.assertEqual(calls[2][calls[2].index('-P') + 1], '2222')
            self.assertEqual(calls[2][calls[2].index('-i') + 1], str(key.resolve()))
            self.assertNotIn(str(key), calls[2][-3:])
            self.assertTrue(calls[3][-1].endswith('a' * 40))
            self.assertEqual((root / 'outputs/_transfer/run_vast.sh').read_bytes(), b'#!/bin/bash\necho test\n')
            pack.assert_called_once()

    def test_failed_ssh_probe_stops_before_packing_or_upload(self):
        with patch('sys.argv', ['start_vast.py', '--port', '2222']), \
             patch.object(start_vast, 'pack_data') as pack, \
             patch.object(start_vast.subprocess, 'check_output', return_value='a' * 40), \
             patch.object(start_vast.subprocess, 'run', side_effect=subprocess.CalledProcessError(255, 'ssh')) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                start_vast.main()
            pack.assert_not_called()
            run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
