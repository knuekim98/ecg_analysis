"""Recalculate every exported head probability; this is not full encoder replay."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ecg.beat.cache import ROOT,CLASSES
from ecg.beat.evaluate import score_predictions
from experiments.active.external_pretraining.probe import predict,HEAD
from experiments.active.external_pretraining.data import TRANSFORM
from experiments.active.input_resolution.prepare import validate_cache,sha256


def analyze(folder):
    run=json.loads((folder/'run.json').read_text())
    if (run['protocol']!='external_frozen_stmem_internal8_v1' or run['split']!='fold8'
            or run['head']!=HEAD or run['transform']!=TRANSFORM or run['classes']!=CLASSES):
        raise ValueError('Wrong frozen probe protocol')
    from experiments.active.external_pretraining.run import cohort,ENCODER_SHA,UPSTREAM
    if run['encoder_file_sha256']!=ENCODER_SHA or run['upstream_commit']!=UPSTREAM:
        raise ValueError('Wrong external source')
    if run['source_commit']!=(folder/'source_commit.txt').read_text().strip():raise ValueError('Source revision mismatch')
    info=validate_cache(ROOT/'data/cache',ROOT/'data/ptb-xl/1.0.3',verify_bytes=True)
    if info!=run['input_cache']:raise ValueError('Input cache differs')
    frame,y,train,val=cohort(ROOT/'data/ptb-xl/1.0.3',info)
    saved=pd.read_csv(folder/'cohort.csv').set_index('ecg_id')
    if (not np.array_equal(saved.index,frame.index) or not np.array_equal(saved.patient_id,frame.patient_id)
            or not np.array_equal(saved.strat_fold,frame.strat_fold)
            or not np.array_equal(saved[['true_'+c for c in CLASSES]],y)):
        raise ValueError('Saved cohort differs from metadata')
    comparisons=pd.read_csv(folder/'comparison.csv').set_index('model');checks=[]
    for check in run['checks']:
        name=check['model'];feature_path=folder/(name+'_features.npy');head_path=folder/(name+'_head.npz')
        if sha256(feature_path)!=check['feature_sha256'] or sha256(head_path)!=check['head_sha256']:
            raise ValueError('Feature/head checksum mismatch')
        features=np.load(feature_path,mmap_mode='r');head=np.load(head_path)
        if features.shape!=(len(frame),768) or not np.isfinite(features).all():raise ValueError('Wrong features')
        # Refit only the saved training moments; validation rows must not enter scaling.
        mean=np.asarray(features[train],dtype=np.float64).mean(0)
        scale=np.asarray(features[train],dtype=np.float64).std(0);scale[scale==0]=1
        np.testing.assert_allclose(head['mean'],mean,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(head['scale'],scale,atol=1e-12,rtol=1e-12)
        p=predict(features[val],head)
        exported=pd.read_csv(folder/(name+'_validation_predictions.csv')).set_index('ecg_id')
        if not np.array_equal(exported.index,frame.index[val]) or not np.array_equal(exported[['true_'+c for c in CLASSES]],y[val]):
            raise ValueError('Validation ID/label mismatch')
        error=float(np.max(np.abs(p-exported[['p_'+c for c in CLASSES]].to_numpy())))
        if error>1e-10:raise ValueError('Head prediction replay failed')
        for key,value in score_predictions(y[val],p).items():
            np.testing.assert_allclose(value,comparisons.loc[name,key],rtol=1e-9,atol=1e-9)
        checks.append(dict(model=name,max_head_probability_error=error,
                           train_only_feature_scaling=True,full_encoder_replay=False,
                           remote_cpu_encoder_records=check['cpu_records']))
    out=ROOT/'outputs/active/external_pretraining'/folder.name;out.mkdir(parents=True,exist_ok=True)
    (out/'replay.json').write_text(json.dumps(dict(records=int(val.sum()),checks=checks),indent=2))
    classes=pd.read_csv(folder/'per_class.csv');fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for ax,metric in zip(axes,('auroc','ap')):
        for model in ('random','pretrained'):
            values=classes.query('model==@model').set_index('diagnostic').loc[CLASSES,metric]
            ax.plot(CLASSES,values,marker='o',label=model)
        ax.set_title('Frozen probe '+metric.upper());ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'classes.png',dpi=160);plt.close(fig)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    analyze(parser.parse_args().checkpoint_dir.resolve())
