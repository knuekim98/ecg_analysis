"""Download only the official public encoder, pinned by its inspected SHA256."""
import argparse
import hashlib
from pathlib import Path
import requests
from tqdm.auto import tqdm

URL='https://drive.usercontent.google.com/download?id=1E7J-A1HqWa2f08T6Sfk5uWk-_CFJhOYQ&export=download&confirm=t'
SHA='6f63d370fd1a2ccf2fbddd681571adf985eeae3f652973f0071342a39b7793d6'
SIZE=340663413


def prepare(path):
    if path.exists():
        if path.stat().st_size!=SIZE or hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
            raise ValueError('Existing encoder differs; it was not overwritten')
        print('Existing official encoder verified');return
    path.parent.mkdir(parents=True,exist_ok=True);partial=path.with_suffix(path.suffix+'.partial')
    if partial.exists():raise FileExistsError('Inspect incomplete download before retrying')
    digest=hashlib.sha256();size=0
    with requests.get(URL,stream=True,timeout=(30,60)) as response:
        response.raise_for_status()
        if 'text/html' in response.headers.get('content-type',''):raise ValueError('Public binary unavailable')
        with partial.open('xb') as f,tqdm(total=SIZE,unit='B',unit_scale=True,desc='Official ST-MEM encoder') as bar:
            for chunk in response.iter_content(1024*1024):
                size+=len(chunk)
                if size>SIZE:raise ValueError('Unexpected encoder size')
                f.write(chunk);digest.update(chunk);bar.update(len(chunk))
    if size!=SIZE or digest.hexdigest()!=SHA:raise ValueError('Official encoder checksum mismatch')
    partial.rename(path);print('Downloaded official encoder; exact SHA verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    prepare(parser.parse_args().output)
