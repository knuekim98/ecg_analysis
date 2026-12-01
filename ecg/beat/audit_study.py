"""Verify fixed weights/exports and measure patient-paired crop robustness."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.analysis import load_exports, robustness_bootstrap, OFFSETS
from ecg.beat.cache import ROOT, CLASSES, PEAK_FILE
from ecg.beat.check_alignment import predict
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.summarize_study import validate_run, checkpoint_stem
from ecg.paths import output_dir


def audit(folder, study, seed=42, destination=None, decay_study=False, replay_only=False, precision_dir=None):
    if study == 'pretrain':
        from experiments.active.masked_pretraining.model import PretrainModel as Model, MODEL_NAMES
        keys = ('control', 'masked')
    elif study == 'quant':
        from experiments.active.quantitative_features.model import QuantModel as Model, MODEL_NAMES
        from experiments.active.quantitative_features.data import build_feature_loaders
        keys = ('control', 'real')
    elif study == 'rank':
        from experiments.active.ranking_loss.model import RankingModel as Model, MODEL_NAMES
        keys = ('control', 'ranking')
    elif study == 'balance':
        from experiments.active.class_balance.model import BalanceModel as Model, MODEL_NAMES
        keys = ('control', 'bounded')
    elif study == 'experts':
        from experiments.active.morphology_experts.model import ExpertModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'head':
        from experiments.active.nonlinear_readout.model import ReadoutModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'context':
        from experiments.active.extended_context.model import ContextModel as Model, MODEL_NAMES, KEYS as keys
        from experiments.active.extended_context.data import build_context_loaders
    elif study == 'combo':
        from experiments.active.residual_ema.model import CombinedModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'alias':
        from experiments.active.anti_alias.model import AntiAliasModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'depth':
        from experiments.active.encoder_depth.model import DepthModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'hz':
        from experiments.active.input_resolution.model import ResolutionModel as Model, MODEL_NAMES, KEYS as keys
        from experiments.active.input_resolution.data import build_resolution_loaders
    elif study == 'width':
        from experiments.active.encoder_capacity.model import CapacityModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'grid':
        from experiments.active.sampling_grid.model import GridModel as Model, MODEL_NAMES, KEYS as keys
        from experiments.active.sampling_grid.data import build_grid_loaders
    elif study == 'ssl':
        from experiments.active.latent_pretraining.model import LatentModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'mix':
        from experiments.active.representation_mixup.model import MixupModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'pool':
        from experiments.active.pooling_shrinkage.model import PoolingModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'confidence':
        from experiments.active.annotation_weighting.model import ConfidenceModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'curve':
        from experiments.active.data_scaling.model import ScalingModel as Model, MODEL_NAMES, KEYS as keys, FRACTIONS
        from experiments.active.data_scaling.data import build_scaling_loaders
    elif study == 'sam':
        from experiments.active.sharpness.model import SharpnessModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'wander':
        from experiments.active.baseline_wander.model import WanderModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'noise':
        from experiments.active.signal_noise.model import NoiseModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'asl':
        from experiments.active.asymmetric_loss.model import AsymmetricModel as Model, MODEL_NAMES, KEYS as keys
    elif study == 'ema':
        from experiments.active.weight_averaging.model import AverageModel as Model, MODEL_NAMES
        keys = ('control', 'ema')
        if decay_study:
            from experiments.active.weight_averaging.model import DECAY_MODEL_NAMES as MODEL_NAMES
            keys = ('control','ema','ema09','ema0999')
    else:
        from experiments.active.template_morphology.model import TemplateModel as Model, MODEL_NAMES
        keys = ('control', 'mean', 'median')
    output = Path(destination) if destination is not None else output_dir(study) / folder.name
    output.mkdir(parents=True, exist_ok=True)
    data, cache = ROOT/'data/ptb-xl/1.0.3', ROOT/'data/cache'
    stems = {k: checkpoint_stem(n, study, seed) for k, n in zip(keys, MODEL_NAMES)}
    fold=9
    if study in ('quant','rank','ema','balance','head','context','combo','alias','depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
        field={'quant':'quantitative','rank':'ranking','ema':'averaging','balance':'balancing','head':'head_readout','context':'context','combo':'averaging','alias':'anti_alias','depth':'encoder_depth','hz':'resolution','asl':'asymmetric_loss','ssl':'latent','noise':'signal_noise','wander':'baseline_wander','sam':'sharpness','curve':'data_scaling','confidence':'confidence_weights','experts':'morphology_experts','mix':'representation_mixup','pool':'pooling','grid':'sampling_grid','width':'encoder_capacity'}[study]
        fold=json.loads((folder/(stems['control']+'_validation')/'run.json').read_text())[field]['validation_fold']
    split=f'fold{fold}'
    metadata, _, _, frames, runs = load_exports(folder, data, stems, validation_fold=fold)
    ids = frames['control'].index
    y = frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    patients = metadata.loc[ids].patient_id.to_numpy()
    bridge=None
    if precision_dir is not None:
        if study!='alias':raise ValueError('Precision bridge is only validated for anti-alias models')
        from experiments.active.anti_alias.precision import load_reference
        bridge,precision_checks=load_reference(precision_dir,ids,y)
    torch.set_num_threads(4)
    replay, shifted, counts, loaders = [], {}, None, None
    for key, name in zip(keys, MODEL_NAMES):
        run = runs[key]
        validate_run(run, name, study, seed)
        path = folder / (stems[key]+'.pt')
        state = torch.load(path, map_location='cpu')
        assert {k:v for k,v in state.items() if k!='model'} == {k:v for k,v in run.items() if k!='validation'}
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        alignment = folder/(stems[key]+'_alignment')
        info = json.loads((alignment/'summary.json').read_text())
        assert info['checkpoint_sha256']==sha and info['split']==split and info['records']==len(ids)
        assert hashlib.sha256((cache/PEAK_FILE).read_bytes()).hexdigest()==run['qrs_cache_sha256']
        if loaders is None or study in ('hz','curve','grid'):
            if study=='grid':
                loaders,classes,manifest=build_grid_loaders(data,cache,batch_size=128,normalization=run['normalization'],arm=run['sampling_grid']['arm'])
            elif study=='curve':
                loaders,classes,manifest=build_scaling_loaders(data,cache,batch_size=128,validation_fold=8,fraction=FRACTIONS[name])
                assert loaders['train'].dataset.scaling==run['data_scaling']
                from experiments.active.data_scaling.data import verify_refitted_scale
                scale_error=verify_refitted_scale(loaders['train'].dataset.normalization,run['normalization'])
                # After the independent fit check, replay the exact saved scale.
                for loader in loaders.values():loader.dataset.normalization=run['normalization']
            elif study=='hz':
                loaders, classes, manifest = build_resolution_loaders(data,cache,batch_size=128,
                    normalization=run['normalization'],arm=run['resolution']['arm'])
                assert loaders['train'].dataset.resolution_cache==run['resolution_cache']
            elif study=='quant':
                loaders, classes, manifest = build_feature_loaders(data, cache, batch_size=128,
                    normalization=run['normalization'], feature_settings=run['quantitative'], validation_fold=fold)
            elif study=='context':
                loaders, classes, manifest = build_context_loaders(data, cache, batch_size=128,
                    normalization=run['normalization'], validation_fold=fold)
            else:
                loaders, classes, manifest = build_dataloaders(data, cache, batch_size=128,
                    normalization=run['normalization'], validation_fold=fold)
        assert classes==state['classes'] and manifest==state['qrs_manifest']
        model = Model(name).eval()
        model.load_state_dict(state['model'], strict=True)
        p, actual_y, actual_ids, n = predict(model, loaders['val'], torch.device('cpu'), f'Replay {key}')
        assert actual_ids==list(ids) and np.array_equal(y,actual_y) and np.array_equal(n,frames[key].n_beats)
        error = float(np.abs(p-frames[key][['p_'+c for c in CLASSES]].to_numpy()).max())
        record=dict(model=key, checkpoint_sha256=sha, max_probability_error=error)
        if study=='curve':record['refitted_scale_absolute_error']=scale_error
        if bridge is None:
            assert error < 2e-5, error
        else:
            ref=precision_checks[key]
            assert ref['checkpoint_sha256']==sha and ref['normalization']==run['normalization'] and ref['qrs_sha256']==run['qrs_cache_sha256']
            cpu_ieee=float(np.abs(p-bridge[key+'_ieee']).max())
            gpu_export=float(np.abs(bridge[key+'_tf32']-frames[key][['p_'+c for c in CLASSES]].to_numpy()).max())
            assert cpu_ieee<2e-5 and gpu_export<2e-5,(cpu_ieee,gpu_export)
            record.update(verification='CPU vs GPU IEEE; GPU TF32 vs original export',cpu_vs_gpu_ieee=cpu_ieee,gpu_tf32_vs_export=gpu_export)
        replay.append(record)
        shifted[key] = {}
        for offset in OFFSETS:
            f = pd.read_csv(alignment/f'offset_{offset:+d}ms.csv').set_index('ecg_id')
            assert f.index.is_unique and set(f.index)==set(ids)
            f = f.loc[ids]
            assert np.array_equal(f[['true_'+c for c in CLASSES]], y)
            if counts is None: counts=f.n_beats.to_numpy()
            assert np.array_equal(counts, f.n_beats)
            q = f[['p_'+c for c in CLASSES]].to_numpy()
            assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
            shifted[key][offset] = q
    (output/'replay.json').write_text(json.dumps(dict(split=split,records=len(ids),patients=len(np.unique(patients)),checks=replay),indent=2))
    if replay_only:
        print(json.dumps(replay,indent=2))
        return
    contrasts = [(k,'control') for k in keys[1:]]
    if study=='experts':
        from experiments.active.morphology_experts.model import CONTRASTS as contrasts
    if study=='curve':contrasts=[('control','half'),('half','quarter'),('control','quarter')]
    if study=='confidence':contrasts=[('confidence','classmean'),('confidence','control'),('classmean','control')]
    if study=='template': contrasts.append(('median','mean'))
    if study=='head': contrasts.append(('gelu','affine'))
    if study=='depth': contrasts.append(('temporal','pointwise'))
    if study=='context': contrasts.append(('real','anchor'))
    if study=='combo':
        from experiments.active.residual_ema.model import ROBUST_CONTRASTS as contrasts
    if decay_study: contrasts.extend([('ema09','ema'),('ema0999','ema')])
    robust=[]
    for candidate,reference in contrasts:
        result=robustness_bootstrap(y,{'control':shifted[reference],'multi':shifted[candidate]},patients)
        result.insert(0,'contrast',f'{candidate} minus {reference}')
        robust.append(result)
    pd.concat(robust).to_csv(output/'robustness_paired_deltas.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    from sklearn.metrics import roc_auc_score
    for key,run in runs.items():
        axes[0].plot(OFFSETS,[roc_auc_score(y,shifted[key][o],average='macro') for o in OFFSETS],'o-',label=key)
        h=pd.DataFrame(run['history'])
        axes[1].plot(h.epoch,h.val_loss,label=key+' val')
        if (study!='ema' or key=='control') and not (study=='combo' and run['averaging']['role']=='ema'):
            label='shared online train' if study=='ema' else key+' train'
            if study=='balance' and key=='bounded':label='bounded weighted train'
            axes[1].plot(h.epoch,h.train_bce,'--',
                         label=label)
    axes[0].set(xlabel='Offset (ms)',ylabel='Macro-AUROC',title='Matched-token robustness')
    axes[1].set(xlabel='Epoch',ylabel='BCE',title='Learning curves')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'audit.png',dpi=180);plt.close(fig)
    print(json.dumps(replay,indent=2)); print(pd.concat(robust).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',choices=('pretrain','template','quant','rank','ema','balance','head','context','combo','alias','depth'),required=True)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--decay-study',action='store_true')
    args=parser.parse_args()
    audit(args.checkpoint_dir,args.study,args.seed,args.output_dir,args.decay_study)
