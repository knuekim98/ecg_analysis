"""Validate and compare pre-specified arms on their recorded development fold."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ecg.beat.analysis import load_exports, paired_deltas, binary_scores
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.consistency import MODEL_NAMES, WEIGHTS
from ecg.paths import checkpoint_dir


def checkpoint_stem(name, study='consistency', seed=42):
    return f'{study}_{name}_qrs-v1_seed{seed}'


def validate_run(run,name,study='consistency',seed=42):
    weight,parameters=WEIGHTS.get(name),215461
    if study=='readout':
        from experiments.archive.coarse_readout.model import WEIGHTS as READOUT_WEIGHTS, PARAMETERS, READOUT_CONFIGS
        weight,parameters=READOUT_WEIGHTS[name],PARAMETERS[name]
    elif study=='template':
        from experiments.active.template_morphology.model import CONFIGS
        weight,parameters=1.,215466
        if run['template']!=CONFIGS[name]:
            raise ValueError('Wrong template protocol')
    elif study=='quant':
        from experiments.active.quantitative_features.data import PROTOCOLS, FEATURES
        from experiments.active.quantitative_features.model import PARAMETERS
        weight,parameters=1.,PARAMETERS
        info=run['quantitative']
        fold=info['validation_fold']
        if (fold not in PROTOCOLS or info['protocol']!=PROTOCOLS[fold] or info['train_folds']!=list(range(1,fold))
                or info['features']!=list(FEATURES)
                or not info['missing_flags'] or info['scaler']['clip']!=5.
                or info['head']!='10_to_16_GELU_to_5_zero_final'
                or run.get('validation_split')!=f'fold{fold}'
                or run['normalization'].get('fit_split')!=f'labeled_train_folds_1_to_{fold-1}'):
            raise ValueError('Wrong quantitative internal-development protocol')
    elif study=='rank':
        from experiments.active.ranking_loss.model import ranking_settings
        weight=1.
        fold=run['ranking']['validation_fold']
        if (run['ranking']!=ranking_settings(name,fold)
                or run.get('validation_split')!=f'fold{fold}'
                or run['normalization'].get('fit_split')!=f'labeled_train_folds_1_to_{fold-1}'):
            raise ValueError('Wrong ranking protocol or normalization split')
    elif study=='balance':
        from experiments.active.class_balance.model import settings_from_counts
        weight=1.
        info=run['balancing']
        if (info!=settings_from_counts(info['counts'],info['train_records_sha256'],name)
                or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'):
            raise ValueError('Wrong combination-weighting protocol or normalization split')
    elif study=='experts':
        from experiments.active.morphology_experts.model import expert_settings, PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['morphology_experts']!=expert_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):
            raise ValueError('Wrong morphology experts protocol')
    elif study=='head':
        from experiments.active.nonlinear_readout.model import readout_settings, PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['head_readout']!=readout_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):
            raise ValueError('Wrong nonlinear readout protocol or normalization split')
    elif study=='context':
        from experiments.active.extended_context.model import context_settings, PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['context']!=context_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):
            raise ValueError('Wrong extended context protocol or normalization split')
    elif study=='combo':
        from experiments.active.residual_ema.model import averaging_settings, head_settings, PARAMETERS, DECAYS
        weight,parameters=1.,PARAMETERS[name]
        if (run['averaging']!=averaging_settings(name,8) or run['head_readout']!=head_settings(name)
                or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or run['ema_updates']!=len(run['history'])*run['steps_per_epoch']):
            raise ValueError('Wrong residual/EMA factorial protocol')
        field='ema_val_loss' if name in DECAYS else 'online_val_loss'
        if any(h['val_loss']!=h[field] for h in run['history']):
            raise ValueError('Wrong factorial checkpoint selection history')
    elif study=='alias':
        from experiments.active.anti_alias.model import alias_settings
        weight=1.
        if (run['anti_alias']!=alias_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):
            raise ValueError('Wrong anti-alias protocol')
    elif study=='depth':
        from experiments.active.encoder_depth.model import depth_settings, PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['encoder_depth']!=depth_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):
            raise ValueError('Wrong encoder depth or precision protocol')
    elif study=='hz':
        from experiments.active.input_resolution.model import resolution_settings, PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['resolution']!=resolution_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'):
            raise ValueError('Wrong resolution protocol or normalization')
    elif study=='pool':
        from experiments.active.pooling_shrinkage.model import pooling_settings
        weight=1.
        if (run['pooling']!=pooling_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'):
            raise ValueError('Wrong pooling shrinkage protocol')
    elif study=='width':
        from experiments.active.encoder_capacity.model import capacity_settings,PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['encoder_capacity']!=capacity_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):raise ValueError('Wrong capacity protocol')
    elif study=='grid':
        from experiments.active.sampling_grid.model import grid_settings,PARAMETERS
        weight,parameters=1.,PARAMETERS[name]
        if (run['sampling_grid']!=grid_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'
                or len(run.get('shared_initial_state_sha256',''))!=64):raise ValueError('Wrong sampling-grid protocol')
    elif study=='mix':
        from experiments.active.representation_mixup.model import mixup_settings
        weight=1.
        if (run['representation_mixup']!=mixup_settings(name,seed) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'):
            raise ValueError('Wrong representation mixup protocol')
    elif study=='confidence':
        from experiments.active.annotation_weighting.model import MODES,PROTOCOL,PRECISION
        weight=1.;info=run['confidence_weights']
        if (info['protocol']!=PROTOCOL or info['mode']!=MODES[name] or info['precision']!=PRECISION
                or info['low_positive_weight']!=.5 or info['known_high_boundary']!=80 or info['unknown_weight']!=1.
                or run.get('validation_split')!='fold8' or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'):
            raise ValueError('Wrong bounded annotation protocol')
    elif study=='curve':
        from experiments.active.data_scaling.model import FRACTIONS,PROTOCOL,PRECISION
        weight=1.
        info=run['data_scaling']
        if (info['protocol']!=PROTOCOL or info['fraction']!=FRACTIONS[name] or info['precision']!=PRECISION
                or run.get('validation_split')!='fold8' or len(run['history'])!=40
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7_subset_'+str(int(FRACTIONS[name]*100))):
            raise ValueError('Wrong fixed-update scaling protocol')
    elif study=='sam':
        from experiments.active.sharpness.model import sharpness_settings
        weight=1.
        if run['sharpness']!=sharpness_settings(name) or run.get('validation_split')!='fold8' or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7':
            raise ValueError('Wrong sharpness protocol')
        if any(not np.isfinite(h['train_perturbed_loss']) or not 0<=h['train_perturbation_norm']<=run['sharpness']['rho']+1e-6 for h in run['history']):
            raise ValueError('Invalid SAM diagnostic')
    elif study=='wander':
        from experiments.active.baseline_wander.model import wander_settings
        weight=1.
        if run['baseline_wander']!=wander_settings(name) or run.get('validation_split')!='fold8' or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7':
            raise ValueError('Wrong baseline-wander protocol')
    elif study=='noise':
        from experiments.active.signal_noise.model import noise_settings
        weight=1.
        if run['signal_noise']!=noise_settings(name) or run.get('validation_split')!='fold8' or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7':
            raise ValueError('Wrong noise protocol')
    elif study=='asl':
        from experiments.active.asymmetric_loss.model import loss_settings
        weight=1.
        if (run['asymmetric_loss']!=loss_settings(name) or run.get('validation_split')!='fold8'
                or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7'):
            raise ValueError('Wrong asymmetric-loss protocol')
    elif study=='ema':
        from experiments.active.weight_averaging.model import averaging_settings, MODEL_NAMES as AVG_NAMES
        weight=1.
        fold=run['averaging']['validation_fold']
        decay_study='comparison_decays' in run['averaging']
        if (run['averaging']!=averaging_settings(name,fold,decay_study) or run.get('validation_split')!=f'fold{fold}'
                or run['normalization'].get('fit_split')!=f'labeled_train_folds_1_to_{fold-1}'
                or run['ema_updates']!=len(run['history'])*run['steps_per_epoch']):
            raise ValueError('Wrong EMA averaging protocol, split or update count')
        field='online_val_loss' if name==AVG_NAMES[0] else 'ema_val_loss'
        if any(h['val_loss']!=(h['decay_val_losses'][name] if decay_study and name!=AVG_NAMES[0] else h[field]) for h in run['history']):
            raise ValueError('Wrong online/EMA validation loss for selection')
    elif study in ('pretrain','ssl'):
        if study=='ssl':
            from experiments.active.latent_pretraining.model import MODEL_NAMES as PRETRAIN_NAMES, CONFIG
            if run.get('validation_split')!='fold8' or run['normalization'].get('fit_split')!='labeled_train_folds_1_to_7':
                raise ValueError('Wrong latent pretraining split')
        else:
            from experiments.active.masked_pretraining.model import MODEL_NAMES as PRETRAIN_NAMES, CONFIG
        weight=1.
        info=run['pretraining']
        method='random' if name==PRETRAIN_NAMES[0] else ('same_beat_vicreg' if study=='ssl' else 'masked_reconstruction')
        if info['method']!=method:
            raise ValueError('Wrong initialization protocol')
        if method=='random':
            if info['checkpoint_sha256'] is not None or info['training_seconds']!=0:
                raise ValueError('Random control unexpectedly pretrained')
        elif info['config']!=CONFIG or not info['bn_reset'] or len(info['checkpoint_sha256'])!=64:
            raise ValueError('Wrong pretraining transfer protocol')
    expected=dict(family=study,model_name=name,seed=seed,parameters=parameters,
        batch_size=128,lr=3e-4,weight_decay=.01,max_epochs=40,patience=5,cpu_threads=4,
        augmentation=dict(train_record_crop_samples_100hz=4,train_views=2,
                          validation_jitter_samples=0,edge_policy='clip_keep_tokens'),
        consistency=dict(weight=weight,divergence='mean_bernoulli_js',
                         forward_order='view1_then_view2',bn_updates_per_step=2))
    if study=='curve':expected['patience']=41
    if study=='readout':
        expected['readout']=READOUT_CONFIGS[name]
    for key,value in expected.items():
        if run.get(key)!=value:
            raise ValueError(f'Wrong {study} protocol: {name}/{key}')
    if run['best_epoch']!=min(run['history'],key=lambda h:h['val_loss'])['epoch']:
        raise ValueError('Checkpoint was not selected by original-window validation BCE')
    for h in run['history']:
        expected_loss=h['train_bce']+weight*h['train_js']
        if study in ('asl','confidence','mix'):expected_loss=h['train_supervised']+weight*h['train_js']
        if study=='rank':
            if not np.isfinite(h['train_rank']) or h['train_rank']<0:
                raise ValueError('Invalid ranking loss')
            expected_loss+=run['ranking']['weight']*h['train_rank']
        if not np.isclose(h['train_loss'],expected_loss,atol=1e-7,rtol=1e-5):
            raise ValueError('Training loss components disagree')


def summarize(folder,data_dir,study='consistency',seed=42,decay_study=False):
    folder=Path(folder)
    names,keys,hash_field=MODEL_NAMES,('control','js'),'initial_state_sha256'
    if study=='readout':
        from experiments.archive.coarse_readout.model import MODEL_NAMES as READOUT_NAMES
        names,keys,hash_field=READOUT_NAMES,('control','coarse'),'shared_initial_state_sha256'
    elif study=='pretrain':
        from experiments.active.masked_pretraining.model import MODEL_NAMES as PRETRAIN_NAMES
        names,keys,hash_field=PRETRAIN_NAMES,('control','masked'),'shared_initial_state_sha256'
    elif study=='template':
        from experiments.active.template_morphology.model import MODEL_NAMES as TEMPLATE_NAMES
        names,keys=TEMPLATE_NAMES,('control','mean','median')
    elif study=='quant':
        from experiments.active.quantitative_features.model import MODEL_NAMES as QUANT_NAMES
        names,keys=QUANT_NAMES,('control','real')
    elif study=='rank':
        from experiments.active.ranking_loss.model import MODEL_NAMES as RANK_NAMES
        names,keys=RANK_NAMES,('control','ranking')
    elif study=='balance':
        from experiments.active.class_balance.model import MODEL_NAMES as BALANCE_NAMES
        names,keys=BALANCE_NAMES,('control','bounded')
    elif study=='experts':
        from experiments.active.morphology_experts.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='head':
        from experiments.active.nonlinear_readout.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='context':
        from experiments.active.extended_context.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='combo':
        from experiments.active.residual_ema.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='alias':
        from experiments.active.anti_alias.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='depth':
        from experiments.active.encoder_depth.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='hz':
        from experiments.active.input_resolution.model import MODEL_NAMES as names, KEYS as keys
    elif study=='ssl':
        from experiments.active.latent_pretraining.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='confidence':
        from experiments.active.annotation_weighting.model import MODEL_NAMES as names, KEYS as keys
    elif study=='mix':
        from experiments.active.representation_mixup.model import MODEL_NAMES as names, KEYS as keys
    elif study=='pool':
        from experiments.active.pooling_shrinkage.model import MODEL_NAMES as names, KEYS as keys
    elif study=='width':
        from experiments.active.encoder_capacity.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='grid':
        from experiments.active.sampling_grid.model import MODEL_NAMES as names, KEYS as keys
        hash_field='shared_initial_state_sha256'
    elif study=='curve':
        from experiments.active.data_scaling.model import MODEL_NAMES as names, KEYS as keys
    elif study=='sam':
        from experiments.active.sharpness.model import MODEL_NAMES as names, KEYS as keys
    elif study=='wander':
        from experiments.active.baseline_wander.model import MODEL_NAMES as names, KEYS as keys
    elif study=='noise':
        from experiments.active.signal_noise.model import MODEL_NAMES as names, KEYS as keys
    elif study=='asl':
        from experiments.active.asymmetric_loss.model import MODEL_NAMES as names, KEYS as keys
    elif study=='ema':
        from experiments.active.weight_averaging.model import MODEL_NAMES as AVG_NAMES
        names,keys=AVG_NAMES,('control','ema')
        if decay_study:
            from experiments.active.weight_averaging.model import DECAY_MODEL_NAMES
            names,keys=DECAY_MODEL_NAMES,('control','ema','ema09','ema0999')
    stems={key:checkpoint_stem(name,study,seed) for key,name in zip(keys,names)}
    fold=9
    if study in ('quant','rank','ema','balance','head','context','combo','alias','depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
        field={'quant':'quantitative','rank':'ranking','ema':'averaging','balance':'balancing','head':'head_readout','context':'context','combo':'averaging','alias':'anti_alias','depth':'encoder_depth','hz':'resolution','asl':'asymmetric_loss','ssl':'latent','noise':'signal_noise','wander':'baseline_wander','sam':'sharpness','curve':'data_scaling','confidence':'confidence_weights','experts':'morphology_experts','mix':'representation_mixup','pool':'pooling','grid':'sampling_grid','width':'encoder_capacity'}[study]
        fold=json.loads((folder/(stems['control']+'_validation')/'run.json').read_text())[field]['validation_fold']
    metadata,_,_,frames,runs=load_exports(folder,data_dir,stems,validation_fold=fold)
    ids=frames['control'].index
    y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    rows,classes,alignment=[],[],[]
    counts=None
    for key,name in zip(stems,names):
        run=runs[key]
        validate_run(run,name,study,seed)
        fields=('num_workers','device','torch_version',hash_field)
        if study=='hz':fields+=('resolution_cache',)
        if study in ('rank','ema','balance','head','context','combo','alias','depth','grid','width'):
            fields+=('normalization','qrs_cache_sha256')
        if study=='ema':
            fields+=('online_final_state_sha256','ema_updates','steps_per_epoch','training_seconds')
        for field in fields:
            if run[field]!=runs['control'][field]:
                raise ValueError(f'Unmatched {field}')
        if study=='experts' and key=='max' and run['initial_state_sha256']!=runs['mean']['initial_state_sha256']:
            raise ValueError('Mean/max experts must have identical full initialization')
        if study=='context' and key=='real' and run['initial_state_sha256']!=runs['control']['initial_state_sha256']:
            raise ValueError('Padded/real context models must have identical full initialization')
        if study=='combo':
            from experiments.active.residual_ema.model import group
            online_key=keys[list(names).index(group(name)[0])]
            parent=runs[online_key]
            for field in ('initial_state_sha256','online_final_state_sha256','ema_updates','steps_per_epoch','training_seconds','head_readout'):
                if run[field]!=parent[field]:raise ValueError('Factorial pair must share one trajectory')
            for field in ('epoch','train_loss','train_bce','train_js','online_val_loss','ema_val_loss'):
                if [h[field] for h in run['history']]!=[h[field] for h in parent['history']]:
                    raise ValueError('Factorial pair history mismatch')
        if study=='quant' and run['quantitative']!=runs['control']['quantitative']:
            raise ValueError('Unmatched quantitative fitting protocol')
        if study=='rank' and run['ranking']['validation_fold']!=fold:
            raise ValueError('Unmatched ranking split')
        if study=='ema':
            if run['averaging']['validation_fold']!=fold or ('comparison_decays' in run['averaging'])!=decay_study:
                raise ValueError('Unmatched EMA fold or decay comparison')
            for field in ('epoch','train_loss','train_bce','train_js','online_val_loss','ema_val_loss')+ (('decay_val_losses',) if decay_study else ()):
                if [h[field] for h in run['history']]!=[h[field] for h in runs['control']['history']]:
                    raise ValueError('Online and EMA must share a single trajectory/history')
        p=frames[key][['p_'+c for c in CLASSES]].to_numpy()
        classes.extend({"model":key,"class":c,**binary_scores(y[:,k],p[:,k])} for k,c in enumerate(CLASSES))
        for offset in (-40,-20,0,20,40):
            f=pd.read_csv(folder/(stems[key]+'_alignment')/f'offset_{offset:+d}ms.csv').set_index('ecg_id')
            if not f.index.is_unique or set(f.index)!=set(ids):
                raise ValueError('Alignment record mismatch')
            f=f.loc[ids]
            if not np.array_equal(f[['true_'+c for c in CLASSES]],y):
                raise ValueError('Alignment label mismatch')
            if counts is None:
                counts=f.n_beats.to_numpy()
            if not np.array_equal(counts,f.n_beats):
                raise ValueError('Alignment requires identical tokens across models and offsets')
            q=f[['p_'+c for c in CLASSES]].to_numpy()
            if not np.isfinite(q).all() or ((q<0)|(q>1)).any():
                raise ValueError('Invalid alignment probabilities')
            alignment.append(dict(model=key,offset_ms=offset,tokens=int(counts.sum()),
                macro_auroc=roc_auc_score(y,q,average='macro'),macro_ap=average_precision_score(y,q,average='macro')))
        part=pd.DataFrame(alignment).query('model == @key').set_index('offset_ms')
        worst=part.macro_auroc.idxmin()
        rows.append(dict(model=key,parameters=run['parameters'],best_epoch=run['best_epoch'],epochs_run=len(run['history']),
            training_seconds=run['training_seconds'],**run['validation'],
            worst_offset_auroc=part.loc[worst,'macro_auroc'],worst_offset_ms=int(worst),
            mean_shift_auroc=part.drop(0).macro_auroc.mean(),
            zero_to_worst_drop=part.loc[0,'macro_auroc']-part.loc[worst,'macro_auroc']))
        if study=='curve':
            info=run['data_scaling']
            rows[-1].update(train_patients=info['train_patients'],train_records=info['train_records'],
                fraction=info['fraction'],updates=len(run['history'])*info['steps_per_round'],
                best_updates=run['best_epoch']*info['steps_per_round'],scale_mv=run['normalization']['scale_mv'])
        if study in ('pretrain','ssl'):
            rows[-1].update(pretraining_seconds=run['pretraining']['training_seconds'],
                total_training_seconds=run['training_seconds']+run['pretraining']['training_seconds'])
        if study in ('quant','rank','ema','balance','head','context','combo','alias','depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
            rows[-1].update(split=f'fold{fold}',validation_bce=min(h['val_loss'] for h in run['history']))
    predictions={key:f[['p_'+c for c in CLASSES]].to_numpy() for key,f in frames.items()}
    contrasts=[(key,'control') for key in keys[1:]]
    if study=='confidence':contrasts=[('confidence','classmean'),('confidence','control'),('classmean','control')]
    if study=='experts':
        from experiments.active.morphology_experts.model import CONTRASTS as contrasts
    if study=='curve':contrasts=[('control','half'),('half','quarter'),('control','quarter')]
    if study=='template':
        contrasts.append(('median','mean'))
    if study=='head':
        contrasts.append(('gelu','affine'))
    if study=='depth':
        contrasts.append(('temporal','pointwise'))
    if study=='context':
        contrasts.append(('real','anchor'))
    if study=='combo':
        from experiments.active.residual_ema.model import CONTRASTS as contrasts
    if decay_study:
        contrasts.extend([('ema09','ema'),('ema0999','ema')])
    interactions=None
    if study=='combo':
        from experiments.active.residual_ema.model import INTERACTIONS as interactions
    delta=paired_deltas(y,predictions,metadata.loc[ids].patient_id.to_numpy(),contrasts=contrasts,interactions=interactions)
    for filename,frame in [('comparison',pd.DataFrame(rows)),('per_class',pd.DataFrame(classes)),
                           ('paired_deltas',delta),('alignment',pd.DataFrame(alignment))]:
        frame.to_csv(folder/(filename+'.csv'),index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(delta.to_string(index=False))


def main(study='consistency'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,default=checkpoint_dir(study))
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    if study in ('rank','ema','combo','noise','wander','pool'):
        parser.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    if study=='ema':
        parser.add_argument('--decay-study',action='store_true')
    args=parser.parse_args()
    summarize(args.checkpoint_dir,args.data_dir,study,getattr(args,'seed',42),getattr(args,'decay_study',False))


if __name__=='__main__':
    main()
