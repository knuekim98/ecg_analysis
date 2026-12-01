import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
import pandas as pd
from experiments.active.input_resolution import remote_source as source


class SourceChecks(unittest.TestCase):
    def test_only_labeled_development_source_paths(self):
        frame=pd.DataFrame({'strat_fold':[1,8,9,10],'filename_hr':['records500/00000/00001_hr','records500/01000/01001_hr','x','x']})
        with patch.object(source,'read_metadata',return_value=(None,frame,None)):
            self.assertEqual(len(source.selected_files(Path('unused'))),4)
        frame.loc[0,'filename_hr']='../bad'
        with patch.object(source,'read_metadata',return_value=(None,frame,None)),self.assertRaises(ValueError):
            source.selected_files(Path('unused'))

    def test_download_hash_and_existing_file_protection(self):
        payload=b'official sample';digest=hashlib.sha256(payload).hexdigest()
        response=Mock(content=payload)
        with tempfile.TemporaryDirectory() as tmp,patch.object(source._worker,'session',create=True) as session:
            root=Path(tmp);session.get.return_value=response
            source.download_one((root,'records500/00000/00001_hr.dat',digest))
            source.download_one((root,'records500/00000/00001_hr.dat',digest))
            self.assertEqual(session.get.call_count,1)
            with self.assertRaises(ValueError):source.download_one((root,'records500/00000/00001_hr.dat','wrong'))
            with self.assertRaises(ValueError):source.download_one((root,'../escape',digest))

    def test_promotion_requires_equal_manifest_and_preserves_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            build=Path(tmp)/'build';cache=Path(tmp)/'cache';build.mkdir();cache.mkdir()
            expected={'config':'verified'};(build/source.MANIFEST).write_text(json.dumps(expected))
            for name in source.FILES.values():(build/name).write_bytes(name.encode())
            with self.assertRaises(ValueError):source.promote(build,cache,{'config':'wrong'})
            self.assertFalse(list(cache.iterdir()))
            source.promote(build,cache,expected);source.promote(build,cache,expected)
            name=next(iter(source.FILES.values()))
            # Unlink this test hardlink before replacing; do not change the source inode.
            (cache/name).unlink();(cache/name).write_bytes(b'keep')
            with self.assertRaises(ValueError):source.promote(build,cache,expected)
            self.assertEqual((cache/name).read_bytes(),b'keep')


if __name__=='__main__':unittest.main()
