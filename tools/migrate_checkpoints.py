"""Reorganize local or Drive checkpoints without changing weights or run metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


BASELINES = {
    'cnn_superdiag5_100hz_train-rms-v1.pt': 'reference/baselines/train_rms',
    'ae_tf_superdiag5_100hz_mixup0.2_train-rms-v1.pt': 'reference/baselines/train_rms',
    'cnn_superdiag5_100hz.pt': 'reference/baselines/record_zscore',
    'ae_tf_superdiag5_100hz_mixup0.2.pt': 'reference/baselines/record_zscore',
    'cnn_100hz.pt': 'archive/legacy_baselines',
    'ae-transformer_100hz.pt': 'archive/legacy_baselines',
    'ae-transformer-cnn-stem_100hz.pt': 'archive/legacy_baselines',
}
STUDIES = {'lr_study':'archive/lr_schedule', 'temporal_scale_colab':'archive/temporal_scale',
           'consistency_colab':'reference/crop_consistency', 'readout_colab':'archive/coarse_readout',
           'pretrain_colab':'active/masked_pretraining'}


def inside(root, relative):
    path = (root / relative).resolve()
    if path == root or root not in path.parents:
        raise ValueError(f'Path must remain inside checkpoint root: {path}')
    return path


def plan(root):
    moves = []
    for filename, destination in BASELINES.items():
        if inside(root,filename).exists(): moves.append((filename,f'{destination}/{filename}'))
    for family, fallback in [('approach_a','reference/beat_models'),('approach_b','archive/lead_geometry/stage1_2')]:
        directory=inside(root,family)
        if not directory.exists(): continue
        for item in sorted(directory.iterdir()):
            if item.name=='temporal_scale_local': continue
            destination=STUDIES.get(item.name) if family=='approach_a' else {
                'stage3':'archive/lead_geometry/stage3_temporal',
                'stage4':'archive/lead_geometry/stage4_contrast'}.get(item.name)
            moves.append((item.relative_to(root).as_posix(),destination or f'{fallback}/{item.name}'))
    return moves


def migrate(root, apply=False):
    root=Path(root).resolve()
    if not root.is_dir() or root==Path(root.anchor): raise ValueError('Choose the existing checkpoint directory')
    moves=plan(root)
    cpu=inside(root,'approach_a/temporal_scale_local')
    cpu_files=list(cpu.iterdir()) if cpu.exists() else []
    if any(p.name!='environment.json' or not p.is_file() for p in cpu_files):
        raise ValueError('CPU directory has additional artifacts; inspect it before migrating')
    for source,destination in moves:
        inside(root,source)
        if inside(root,destination).exists(): raise FileExistsError(f'Refusing to overwrite: {destination}')
        print(f'{source} -> {destination}')
    if cpu.exists(): print('Remove untrained CPU directory (environment.json only)')
    if not apply:
        print('Preview only. Add --apply to perform these moves.');return
    if not moves and not cpu.exists(): print('Already organized; no changes.');return
    records=[]
    for source,destination in moves:
        src,dst=inside(root,source),inside(root,destination)
        files=sorted(src.rglob('*')) if src.is_dir() else [src]
        for old in files:
            if not old.is_file(): continue
            inside(root,old.relative_to(root))
            new=dst/old.relative_to(src) if src.is_dir() else dst
            records.append(dict(old=old.relative_to(root).as_posix(),new=new.relative_to(root).as_posix(),
                                sha256=hashlib.sha256(old.read_bytes()).hexdigest()))
    for source,destination in moves:
        src,dst=inside(root,source),inside(root,destination)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(src),str(dst))
    for record in records:
        if hashlib.sha256(inside(root,record['new']).read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError(f'Content changed: {record["new"]}')
    removed=[]
    for file in cpu_files:
        file=inside(root,file.relative_to(root))
        removed.append(dict(path=file.relative_to(root).as_posix(),content=json.loads(file.read_text())))
        file.unlink()
    if cpu.exists(): cpu.rmdir()
    for family in ('approach_a','approach_b'):
        folder=inside(root,family)
        if folder.exists() and not any(folder.iterdir()): folder.rmdir()
    journal=inside(root,'_maintenance/layout_migration.json');journal.parent.mkdir(parents=True,exist_ok=True)
    journal.write_text(json.dumps(dict(files=records,removed_untrained=removed),indent=2),encoding='utf-8')
    print(f'Verified {len(records)} unchanged files; journal: {journal}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'checkpoints')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    migrate(args.root,args.apply)
