import unittest
from unittest.mock import patch,MagicMock
from types import SimpleNamespace
import tempfile
from pathlib import Path
import json
import io
import hashlib
import numpy as np
import torch
from experiments.active.input_resolution.audit import resolution_views
from experiments.active.input_resolution.data import windows250
from experiments.active.input_resolution.model import ResolutionModel,MODEL_NAMES,PARAMETERS,WEIGHTS,resolution_settings
from experiments.active.input_resolution import transfer
from ecg.beat.preprocessing import collate_records
from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.summarize_study import validate_run
from tests.test_beat_system import records


class ResolutionChecks(unittest.TestCase):
    def test_resume_verifies_prefix_before_writing_only_tail(self):
        class Buffer(io.BytesIO):
            def close(self):pass
            def set_pipelined(self,value):pass
        content=b'abcdef'*100
        for mismatch in (False,True):
            output=Buffer(content[:120]);client=MagicMock();sftp=MagicMock()
            client.open_sftp.return_value.__enter__.return_value=sftp
            sftp.stat.return_value.st_size=120
            sftp.open.return_value=output
            module=SimpleNamespace(SSHClient=MagicMock(return_value=client),SSHException=type('SSHError',(Exception,),{}))
            digest=hashlib.sha256(b'wrong' if mismatch else content[:120]).hexdigest()
            with tempfile.TemporaryDirectory() as tmp:
                source=Path(tmp)/'cache.npy';source.write_bytes(content)
                with patch.dict('sys.modules',paramiko=module),patch.object(transfer.subprocess,'check_output',return_value=digest+'  -'):
                    if mismatch:
                        with self.assertRaisesRegex(ValueError,'prefix differs'):
                            transfer.upload_resumable(source,'/cache.uploading','host','root',22,Path('key'),['ssh'])
                        sftp.open.assert_not_called()
                    else:
                        transfer.upload_resumable(source,'/cache.uploading','host','root',22,Path('key'),['ssh'])
                        self.assertEqual(output.getvalue(),content)
                        sftp.open.assert_called_once_with('/cache.uploading','r+b')

    def test_transfer_refuses_existing_different_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.ssh').mkdir();(root/'data/cache').mkdir(parents=True)
            (root/'.ssh/key').touch()
            (root/'.ssh/vast.json').write_text(json.dumps(dict(host='example.org',port=2222,user='root',identity='.ssh/key',data_dir='/workspace/ecg_data/test')))
            (root/'data/cache'/transfer.MANIFEST).write_text('{}')
            with patch.object(transfer,'ROOT',root),patch.object(transfer,'validate_cache',return_value={'files':{'low':{'name':'low.npy','sha256':'a'*64}}}), \
                 patch.object(transfer.subprocess,'run') as execute,patch.object(transfer.subprocess,'check_output',return_value='b'*64+'  low.npy'):
                with self.assertRaisesRegex(ValueError,'Existing remote cache differs'):transfer.main()
                self.assertEqual(execute.call_count,1)

    def test_shape_voltage_and_frequency_separation(self):
        t=np.arange(5000)/500
        wave=np.sin(2*np.pi*10*t)+.2*np.sin(2*np.pi*80*t)
        high,low,down=resolution_views(np.tile(wave,(12,1)))
        self.assertEqual(high.shape,(12,2500));self.assertEqual(down.shape,(12,1000))
        self.assertEqual(high.dtype,np.float32)
        t250=np.arange(2500)/250
        sl=slice(100,-100)
        def amplitude(x,hz):return 2*abs(np.mean(x[0,sl]*np.exp(-2j*np.pi*hz*t250[sl])))
        self.assertAlmostEqual(amplitude(high,10),1.,places=2)
        self.assertAlmostEqual(amplitude(low,10),1.,places=2)
        self.assertGreater(amplitude(high,80),.19)
        self.assertLess(amplitude(low,80),.005)
        expected=np.sin(2*np.pi*10*np.arange(1000)/100)
        self.assertLess(np.sqrt(np.mean((down[0,30:-30]-expected[30:-30])**2)),.01)

    def test_constant_and_invalid_inputs(self):
        high,low,_=resolution_views(np.full((12,5000),.25,dtype=np.float32))
        np.testing.assert_allclose(high,.25,atol=.0002)
        np.testing.assert_allclose(low,.25,atol=.0004)
        with self.assertRaises(ValueError):resolution_views(np.zeros((12,1000)))
        with self.assertRaises(ValueError):resolution_views(np.full((12,5000),np.nan))

    def test_window_duration_voltage_centres_edges_and_empty(self):
        x=np.tile(np.arange(2500,dtype=np.float32),(12,1))
        centres=np.array([30,101,950])
        beats=windows250(x,centres,2.)
        self.assertEqual(beats.shape,(3,12,200))
        np.testing.assert_array_equal(beats[:,0,75],np.rint(centres*2.5)/2)
        self.assertEqual(windows250(x,np.array([],dtype=int),2.).shape,(0,12,200))
        with self.assertRaises(ValueError):windows250(x,[1],1.)

    def test_equal_initial_weights_parameters_mask_and_gradients(self):
        rows=records()
        for row in rows:row['beats']=torch.randn(len(row['beats']),12,200)
        batch=collate_records(rows)
        torch.manual_seed(42);low=ResolutionModel(MODEL_NAMES[0]).eval()
        torch.manual_seed(42);high=ResolutionModel(MODEL_NAMES[1]).eval()
        self.assertEqual(sum(p.numel() for p in high.parameters()),PARAMETERS[MODEL_NAMES[1]])
        for key,value in low.state_dict().items():torch.testing.assert_close(value,high.state_dict()[key],rtol=0,atol=0)
        expected=low(batch);torch.testing.assert_close(expected,high(batch),rtol=0,atol=0)
        expected.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in low.parameters()))
        batch['beats'][~batch['beat_mask']]=1e8
        torch.testing.assert_close(expected,low(batch),rtol=0,atol=0)

    def test_training_protocol_and_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'),resolution_cache={'files':'test'})
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(ResolutionModel,MODEL_NAMES,'hz',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
            validate_run(run,MODEL_NAMES[1],'hz')
            self.assertEqual(run['resolution'],resolution_settings(MODEL_NAMES[1]))
            self.assertEqual(run['resolution_cache'],{'files':'test'})
        commands=run_study.training_commands('data','cache','out',2,'hz')
        self.assertEqual(len(commands),2)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
