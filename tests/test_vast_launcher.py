"""Verify transfer contents and command dispatch without a remote connection."""
import subprocess
import json
import hashlib
import io
import itertools
import tarfile
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock

from tools import start_vast


class VastLauncherChecks(unittest.TestCase):
    def test_parallel_transfer_reuses_only_verified_chunks(self):
        payload=b'a'*1048576+b'b'*11
        manifest=dict(size=len(payload),sha256=hashlib.sha256(payload).hexdigest(),
                      parts=[hashlib.sha256(payload[:1048576]).hexdigest(),hashlib.sha256(payload[1048576:]).hexdigest()])
        transfers=[]
        def run(command,**kwargs):
            if command[-1].startswith('dd '):
                index=int(command[-1].split('skip=')[1].split()[0]);transfers.append(index)
                kwargs['stdout'].write(payload[index*1048576:(index+1)*1048576])
            return subprocess.CompletedProcess(command,0)
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'results.tar.gz'
            with patch.object(start_vast.subprocess,'run',side_effect=run), \
                 patch.object(start_vast.subprocess,'check_output',side_effect=lambda *a,**kw:json.dumps(manifest).encode()):
                start_vast.download_parallel('/workspace/results/run',destination,['ssh'])
                self.assertEqual(destination.read_bytes(),payload);self.assertCountEqual(transfers,[0,1])
                transfers.clear();(Path(tmp)/'chunks/0001.bin').write_bytes(b'bad')
                start_vast.download_parallel('/workspace/results/run',destination,['ssh'])
                self.assertEqual(destination.read_bytes(),payload);self.assertEqual(transfers,[1])
                manifest['sha256']='0'*64
                with self.assertRaises(IOError):start_vast.download_parallel('/workspace/results/run',destination,['ssh'])
                self.assertEqual(destination.read_bytes(),payload)

    def test_sftp_resumes_only_matching_archive_prefix(self):
        payload=b'complete verified archive bytes'
        for prefix in (payload[:7],b'corrupt'):
            with tempfile.TemporaryDirectory() as tmp:
                destination=Path(tmp)/'results.tar.gz';destination.write_bytes(prefix)
                client,sftp,source=MagicMock(),MagicMock(),MagicMock()
                client.open_sftp.return_value.__enter__.return_value=sftp
                sftp.stat.return_value.st_size=len(payload)
                sftp.open.return_value.__enter__.return_value=source
                source.readv.side_effect=lambda blocks:(payload[start:start+size] for start,size in blocks)
                def command(text,**kwargs):
                    value=(hashlib.sha256(payload[:int(text.split()[2])]).hexdigest()+'  -\n').encode() if text.startswith('head ') else b''
                    stdout=io.BytesIO(value);stdout.channel=MagicMock()
                    stdout.channel.recv_exit_status.return_value=0
                    return io.BytesIO(),stdout,io.BytesIO()
                client.exec_command.side_effect=command
                with patch('paramiko.SSHClient',return_value=client):
                    start_vast.download_sftp('/workspace/results/run',destination,'example.org',2222,'root')
                self.assertEqual(destination.read_bytes(),payload)
                self.assertEqual(source.readv.call_args.args[0][0][0],7 if prefix==payload[:7] else 0)

    def test_recurrent_dispatch_requires_fixed_global_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir()
            (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/recurrent_replication/20261201T000000Z\n'
            reference='/workspace/ecg_checkpoints/active/global_architectures/20261201T085639Z'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','recurrent',
                 '--remote-data-dir','/workspace/ecg_data/existing','--reference-dir',reference]), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')) as run:
                start_vast.main()
            self.assertIn(reference,run.call_args.args[0][-1])
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('recurrent',8))

    def test_global_architecture_dispatch_is_internal8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir()
            (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/global_architectures/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','global',
                 '--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')):
                start_vast.main()
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('global',8))

    def test_candidate_finalization_dispatch_is_internal8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir()
            (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/candidate_finalization/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','finalize',
                 '--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')):
                start_vast.main()
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('finalize',8))

    def test_selection_dispatch_uses_fold7_selection_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir()
            (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/checkpoint_selection/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','select',
                 '--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')):
                start_vast.main()
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('select',7))

    def test_ema_uses_internal_fold_and_existing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir()
            (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/weight_averaging/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root), \
                 patch('sys.argv',['start','--host','example.org','--port','2222','--study','ema',
                                   '--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast,'pack_data') as pack, \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')) as run:
                start_vast.main()
            pack.assert_not_called()
            self.assertIn('ema /workspace/ecg_data/existing 8',run.call_args.args[0][-1])
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('ema',8))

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
                return subprocess.CompletedProcess(command, 0, stdout='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/masked_pretraining/20261201T000000Z\n', stderr='')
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
            self.assertIn('a' * 40 + ' pretrain', calls[3][-1])
            self.assertEqual((root / 'outputs/_transfer/run_vast.sh').read_bytes(), b'#!/bin/bash\necho test\n')
            pack.assert_called_once()

    def test_ensemble_stages_use_their_explicit_split_manifests(self):
        for study in ('ensemble','ensemble-final'):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);(root/'tools').mkdir();(root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
                output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/ensemble_selection/20261201T000000Z\n'
                argv=['start','--study',study,'--host','example.org','--port','2222','--remote-data-dir','/workspace/ecg_data/existing']
                with patch.object(start_vast,'ROOT',root),patch('sys.argv',argv),patch.object(start_vast,'pack_data') as pack, \
                     patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                     patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')) as run:
                    start_vast.main()
                pack.assert_not_called()
                self.assertIn(study+' /workspace/ecg_data/existing',run.call_args.args[0][-1])
                receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
                self.assertIsNone(receipt['validation_fold'])

    def test_saved_config_reuses_remote_cache_without_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'tools').mkdir(); (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            (root/'.ssh').mkdir(); (root/'.ssh/key').touch()
            (root/'.ssh/vast.json').write_text(json.dumps(dict(host='example.org',port=2222,identity='.ssh/key',data_dir='/workspace/ecg_data/existing')))
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/template_morphology/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root), patch('sys.argv',['start','--study','template']), \
                 patch.object(start_vast,'pack_data') as pack, \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')) as run:
                start_vast.main()
            pack.assert_not_called()
            upload=run.call_args_list[2].args[0]
            self.assertFalse(any('ecg_transfer.tar' in arg for arg in upload))
            self.assertIn('template /workspace/ecg_data/existing',run.call_args.args[0][-1])
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual(receipt['study'],'template')

    def test_fetch_checks_file_hash_and_refuses_overwrite(self):
        for corrupt,sftp in itertools.product((False,True,'escape','symlink'),(False,True)):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); staging=root/'outputs/_transfer';staging.mkdir(parents=True)
                run_id='20261201T000000Z'
                remote='/workspace/ecg_checkpoints/active/template_morphology/'+run_id
                (staging/'vast_last_run.json').write_text(json.dumps(dict(remote_dir=remote,host='example.org',port=2222)))
                hashes=json.dumps({'exit_code.txt':hashlib.sha256(b'0\n').hexdigest()})
                def download(command,**kwargs):
                    if command[-1].startswith('tar -czf'):
                        content=b'bad' if corrupt else b'0\n'
                        with tarfile.open(fileobj=kwargs['stdout'],mode='w:gz') as archive:
                            entry=tarfile.TarInfo('./exit_code.txt');entry.size=len(content)
                            if corrupt=='escape':entry.name='../escaped.txt'
                            if corrupt=='symlink':
                                entry.type=tarfile.SYMTYPE;entry.linkname='../escaped.txt';entry.size=0
                            archive.addfile(entry,io.BytesIO(content))
                    return subprocess.CompletedProcess(command,0)
                def transfer(remote,archive,*args):
                    with archive.open('wb') as output:download(['tar -czf'],stdout=output)
                with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--host','example.org','--port','2222','--action','fetch']+(['--sftp'] if sftp else [])), \
                     patch.object(start_vast,'download_sftp',side_effect=transfer), \
                     patch.object(start_vast.subprocess,'run',side_effect=download), \
                     patch.object(start_vast.subprocess,'check_output',return_value=hashes):
                    destination=root/'checkpoints/active/template_morphology'/run_id
                    if corrupt:
                        message='Unsafe archive' if isinstance(corrupt,str) else 'verification failed'
                        with self.assertRaisesRegex(ValueError,message):start_vast.main()
                        self.assertFalse(destination.exists())
                        self.assertFalse((staging/('incoming_'+run_id)/'escaped.txt').exists())
                    else:
                        start_vast.main()
                        self.assertEqual((destination/'exit_code.txt').read_bytes(),b'0\n')
                        with self.assertRaises(FileExistsError):start_vast.main()

    def test_failed_ssh_probe_stops_before_packing_or_upload(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(start_vast,'ROOT',Path(tmp)), \
             patch('sys.argv', ['start_vast.py', '--port', '2222']), \
             patch.object(start_vast, 'pack_data') as pack, \
             patch.object(start_vast.subprocess, 'check_output', return_value='a' * 40), \
             patch.object(start_vast.subprocess, 'run', side_effect=subprocess.CalledProcessError(255, 'ssh')) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                start_vast.main()
            pack.assert_not_called()
            run.assert_called_once()

    def test_ranking_confirmation_dispatch_and_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir()
            (root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            result='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/ranking_loss/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','rank',
                 '--validation-fold','9','--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,result,'')) as run:
                start_vast.main()
            self.assertTrue(run.call_args.args[0][-1].endswith(' rank /workspace/ecg_data/existing 9'))
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('rank',9))


if __name__ == '__main__':
    unittest.main()
