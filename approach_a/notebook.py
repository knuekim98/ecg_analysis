"""Forward child stdout/stderr to the notebook, preserving live tqdm carriage returns."""
import codecs
import os
import signal
import subprocess
import sys


def run_live(command, check=True, cwd=None):
    # Notebook streams are Python objects; children cannot inherit them as cell output.
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env={**os.environ, 'PYTHONIOENCODING':'utf-8'},
                          start_new_session=os.name=='posix') as process:
        decoder=codecs.getincrementaldecoder('utf-8')(errors='replace')
        try:
            while chunk := process.stdout.read1(4096):
                sys.stdout.write(decoder.decode(chunk))
                sys.stdout.flush()
            sys.stdout.write(decoder.decode(b'',final=True))
            sys.stdout.flush()
            returncode=process.wait()
        except BaseException:
            # On Colab, stop the runner, trainer and data workers together when interrupted.
            if os.name=='posix':
                try:
                    os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait()
            raise
    if check and returncode:
        raise subprocess.CalledProcessError(returncode,command)
    return subprocess.CompletedProcess(command,returncode)
