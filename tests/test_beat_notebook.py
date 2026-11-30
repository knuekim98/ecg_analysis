"""Exercise notebook output forwarding with small subprocesses, never training."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat.notebook import run_live


class NotebookChecks(unittest.TestCase):
    def test_output_arrives_before_child_exit_and_includes_stderr(self):
        with tempfile.TemporaryDirectory() as temp:
            ack=Path(temp)/'ack'
            class CellStream(io.StringIO):
                def write(self, text):
                    if 'ready' in text:
                        ack.touch()
                    return super().write(text)
            output=CellStream()
            script="""import sys,time
from pathlib import Path
print('ready',flush=True)
limit=time.monotonic()+5
while not Path(sys.argv[1]).exists():
    if time.monotonic()>limit: sys.exit(9)
    time.sleep(.01)
print('stderr visible',file=sys.stderr,flush=True)
sys.stdout.buffer.write(b'\\rprogress 1/2\\rprogress 2/2\\n')
sys.stdout.buffer.write(b'\\xec');sys.stdout.flush()
time.sleep(.01)
sys.stdout.buffer.write(b'\\x99\\x84\\xeb\\xa3\\x8c\\n');sys.stdout.flush()
"""
            with redirect_stdout(output):
                result=run_live([sys.executable,'-u','-c',script,str(ack)])
            self.assertEqual(result.returncode,0)
            self.assertIn('stderr visible',output.getvalue())
            self.assertIn('\rprogress 1/2\rprogress 2/2',output.getvalue())
            self.assertIn('\uc644\ub8cc',output.getvalue())

    def test_tqdm_and_failure_reach_notebook(self):
        output=io.StringIO()
        demo="from tqdm import tqdm; list(tqdm(range(3),desc='Training demo',mininterval=0))"
        with redirect_stdout(output):
            run_live([sys.executable,'-u','-c',
                "import subprocess,sys; subprocess.run([sys.executable,'-u','-c',"+repr(demo)+"],check=True)"])
        self.assertIn('Training demo',output.getvalue())
        self.assertIn('3/3',output.getvalue())
        with redirect_stdout(output),self.assertRaises(subprocess.CalledProcessError) as caught:
            run_live([sys.executable,'-u','-c',"import sys; print('failed',file=sys.stderr); sys.exit(3)"])
        self.assertEqual(caught.exception.returncode,3)
        self.assertIn('failed',output.getvalue())


if __name__=='__main__':
    unittest.main()
