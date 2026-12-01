"""Audit all fixed candidates and freeze the predeclared standalone shortlist."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
import sklearn
import scipy
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm.auto import tqdm
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.evaluate import score_predictions
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.global_architectures.analyze import load_checkpoint, read_prediction
from experiments.active.candidate_finalization.evaluate import evaluate_checkpoint
from experiments.active.candidate_finalization.specs import PROTOCOL, SEEDS, ARMS, CONTRASTS, BASE_REFERENCE, PRECISION

METRICS = ['macro_auroc','macro_ap']+[c+'_auroc' for c in CLASSES]+[c+'_ap' for c in CLASSES]


def vector(y,p):
    auc=roc_auc_score(y,p,average=None)
    ap=average_precision_score(y,p,average=None)
    return np.r_[auc.mean(),ap.mean(),auc,ap]


def paired_bootstrap(y, arrays, patients, repetitions=1000):
    """Average per-seed differences, never averaged probabilities; paired patient clusters."""
    arrays=np.asarray(arrays)
    if arrays.shape != (3,2,*y.shape) or len(patients)!=len(y):
        raise ValueError('Expected three paired seeds on the same labeled records')
    _,groups=np.unique(patients,return_inverse=True)
    members=[np.flatnonzero(groups==i) for i in range(groups.max()+1)]
    def differences(index):
        return np.asarray([vector(y[index],pair[1,index])-vector(y[index],pair[0,index]) for pair in arrays])
    observed=differences(np.arange(len(y)))
    fixed,joint=[],[]
    rng=np.random.default_rng(42)
    for _ in tqdm(range(repetitions),desc='Paired candidate seeds/patients',mininterval=1):
        index=np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))])
        if any(len(np.unique(y[index,c]))!=2 for c in range(y.shape[1])):
            continue
        delta=differences(index)
        fixed.append(delta.mean(0))
        joint.append(delta[rng.integers(0,3,3)].mean(0))
    if len(joint)<2:
        raise ValueError('Insufficient bootstrap replicates')
    rows=[]
    for kind,samples in (('patients_fixed_seeds',fixed),('patients_and_seeds',joint)):
        lo,hi=np.quantile(samples,[.025,.975],axis=0)
        rows.extend(dict(metric=m,uncertainty=kind,delta=float(observed[:,i].mean()),
                         ci95_low=float(lo[i]),ci95_high=float(hi[i]),replicates=len(samples)) for i,m in enumerate(METRICS))
    changes=pd.DataFrame([dict(metric=m,mean_delta=float(observed[:,i].mean()),positive_seeds=int((observed[:,i]>0).sum()),negative_seeds=int((observed[:,i]<0).sum()),
                              new_seeds_mean_delta=float(observed[1:,i].mean()),seed_sd=float(observed[:,i].std(ddof=1)))
                          for i,m in enumerate(METRICS)])
    return pd.DataFrame(rows),changes


def decision(changes, costly=False):
    rows=changes.set_index('metric')
    auc,ap=rows.loc['macro_auroc'],rows.loc['macro_ap']
    harms=[c for c in CLASSES if rows.loc[c+'_auroc','mean_delta']<=-.003 and rows.loc[c+'_auroc','negative_seeds']>=2]
    direction=auc.mean_delta>0 and ap.mean_delta>=0 and auc.positive_seeds>=2 and ap.positive_seeds>=2
    cost_ok=not costly or auc.mean_delta>=.0005 or ap.mean_delta>=.002
    return dict(eligible=bool(direction and not harms and cost_ok),direction_pass=bool(direction),
                class_harm=harms,cost_pass=bool(cost_ok))


def recipe(state):
    keys=('family','model_name','classes','normalization','qrs_manifest','batch_size','lr','weight_decay',
          'max_epochs','patience','augmentation','consistency','averaging','head_readout','sampling_grid',
          'signal_noise','baseline_wander','training','learning_rate','num_workers','cpu_threads',
          'raw_manifest','train_folds','validation_fold','qrs_cache_sha256','parameters')
    result={k:state[k] for k in keys if k in state}
    if 'training' in result:
        result['training']={k:v for k,v in result['training'].items() if k!='seed'}
    return dict(result,precision=PRECISION,validation_split='fold8',seeds=list(SEEDS),
                baseline_correction='record_lead_linear_least_squares_before_cropping' if state['model_name']=='detrend' else None)


def assign_priorities(frozen):
    """Post-analysis resource allocation, separate from predeclared eligibility."""
    reasons = {
        'base': 'Unmodified A+JS reference; never an additional independent EMA trajectory.',
        'bigru': 'Keep dropout 0.2: 0.4 lost AUROC/AP in all seeds. Heterogeneous candidate, not an A replacement.',
        'bigru_dropout': 'Use only if the predeclared replacement rule passes.',
        'ema': 'Consistent three-seed gain; joint AUROC/AP intervals above zero on development fold8.',
        'grid': 'Largest remaining paired mean gain; eligible despite seed variation and higher cost. One bounded combination comparison.',
        'noise': 'First reserve: small three-seed gain and little mean class harm; joint intervals include zero.',
        'detrend': 'Preserve AP/MI signal, but repeated STTC loss and uncertain mean gain make this a reserve.',
        'gelu': 'Small mean gain; historical residual-over-EMA gain was minimal. Keep fixed recipe in reserve.',
        'wander': 'New seeds have near-zero clean gains; preserve synthetic-wander robustness evidence in reserve.'}
    primary = [a for a in (frozen['selected_recurrent_version'], 'ema', 'grid') if a in frozen['selected']]
    reserve = [a for a in ('noise', 'detrend', 'gelu', 'wander') if a in frozen['selected']]
    if set(frozen['selected']) != {'base', *primary, *reserve}:
        raise ValueError('Every eligible candidate must have an explicit resource priority')
    frozen['priorities'] = dict(
        basis='post_analysis_resource_priority_not_a_new_significance_or_eligibility_test',
        reference=['base'], primary=primary, reserve=reserve,
        report='experiments/active/candidate_finalization/RESULTS.md')
    for arm, candidate in frozen['candidates'].items():
        candidate['priority'] = 'reference' if arm == 'base' else 'primary' if arm in primary else 'reserve'
        candidate['priority_reason'] = reasons[arm]
    frozen['excluded_from_first_combination'] = [a for a in ('ema','gelu','detrend','wander','noise','grid') if a not in primary]
    return frozen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    args=parser.parse_args()
    folder=args.checkpoint_dir.resolve()
    record=json.loads((folder/'study.json').read_text())
    if record['protocol']!=PROTOCOL or record['completed_new_fits']!=21 or record['seeds']!=list(SEEDS) or record['precision']!=PRECISION or record['ensembles']:
        raise ValueError('Unexpected or incomplete study')
    pinned=json.loads(Path(__file__).with_name('reference_hashes.json').read_text())
    if record['reference_hashes']!=pinned:
        raise ValueError('Reference pins changed')
    entries=record['entries']
    if len(entries)!=33 or {(e['arm'],e['seed']) for e in entries}!={(a,s) for a in ARMS for s in SEEDS}:
        raise ValueError('Missing or duplicate candidates')
    torch.set_num_threads(4)
    configure_precision()
    out=ROOT/'outputs/active/candidate_finalization'/folder.name
    out.mkdir(parents=True,exist_ok=True)
    arrays,states,checks,conditions,rows={}, {}, [], [], []
    frame0,y0=None,None
    for number,entry in enumerate(entries,1):
        arm,seed=entry['arm'],entry['seed']
        print(f'CPU audit {number}/33: {arm} seed{seed}',flush=True)
        checkpoint=folder/entry['checkpoint']
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=entry['checkpoint_sha256']:
            raise ValueError('Checkpoint hash mismatch')
        audit=folder/entry['audit']
        info=json.loads((audit/'audit.json').read_text())
        if info['checkpoint_sha256']!=entry['checkpoint_sha256'] or info['protocol']!=PROTOCOL or info['precision']!=PRECISION:
            raise ValueError('Audit belongs to a different model or protocol')
        replay,frame,y,state,error=evaluate_checkpoint(arm,checkpoint,None,ROOT/'data/ptb-xl/1.0.3',
            ROOT/'data/cache',0,torch.device('cpu'),include_stress=False)
        if state['seed']!=seed or info['seed']!=seed or info['arm']!=arm:
            raise ValueError('Wrong candidate/seed mapping')
        if frame0 is None:
            frame0,y0=frame,y
        else:
            np.testing.assert_array_equal(frame.index,frame0.index)
            np.testing.assert_array_equal(frame.patient_id,frame0.patient_id)
            np.testing.assert_array_equal(y,y0)
        saved=read_prediction(audit/'clean.csv',frame,y)
        np.testing.assert_allclose(replay,saved,rtol=0,atol=2e-5)
        losses=[h['val_loss'] for h in state['history']]
        if state['best_epoch']!=int(np.argmin(losses))+1:
            raise ValueError('Checkpoint not selected by its own minimum BCE')
        arrays[arm,seed],states[arm,seed]=saved,state
        checks.append(dict(arm=arm,seed=seed,checkpoint_sha256=entry['checkpoint_sha256'],cpu_max_probability_error=max(error,float(np.abs(replay-saved).max()))))
        for metric_record in info['metrics']:
            condition=metric_record['condition']
            p=read_prediction(audit/(condition+'.csv'),frame,y)
            metrics=score_predictions(y,p)
            for key,value in metrics.items():
                np.testing.assert_allclose(value,metric_record[key],rtol=0,atol=1e-7)
            conditions.append(dict(arm=arm,seed=seed,condition=condition,**metrics))
        rows.append(dict(arm=arm,seed=seed,reused=entry['reused'],best_epoch=state['best_epoch'],epochs=len(losses),
                         training_seconds=state['training_seconds'],parameters=info['parameters'],
                         **dict(zip(METRICS[2:],vector(y,saved)[2:])),**score_predictions(y,saved)))
    initial_states={arm:len({states[arm,seed]['initial_state_sha256'] for seed in SEEDS}) for arm in ARMS}
    if any(count!=3 for count in initial_states.values()):
        raise ValueError('A candidate reused an initialization across seed labels')
    baseline=[]
    for seed in SEEDS:
        base=states['base',seed]
        original_path=ROOT/'checkpoints/active'/BASE_REFERENCE.format(seed=seed)
        if hashlib.sha256(original_path.read_bytes()).hexdigest()!=pinned[BASE_REFERENCE.format(seed=seed)]:
            raise ValueError('Original A reference changed')
        original=load_checkpoint(original_path)
        equal=all(torch.equal(v,base['model'][k]) for k,v in original['model'].items())
        if not equal:
            raise ValueError('Base control weights do not reproduce original A')
        for arm in ('ema','detrend','wander_control','wander','noise_control','noise'):
            if states[arm,seed]['initial_state_sha256']!=base['initial_state_sha256']:
                raise ValueError('Unmatched initial base weights')
        if states['gelu',seed]['shared_initial_state_sha256']!=base['initial_state_sha256']:
            raise ValueError('Residual shared initialization differs')
        if states['bigru',seed]['initial_state_sha256']!=states['bigru_dropout',seed]['initial_state_sha256']:
            raise ValueError('Dropout comparison changed initial tensors')
        baseline.append(dict(seed=seed,weights_equal=equal,reference_sha256=pinned[BASE_REFERENCE.format(seed=seed)],
                             original_standalone_training_seconds=original['training_seconds']))
    table=pd.DataFrame(rows)
    condition_table=pd.DataFrame(conditions)
    robustness=condition_table.pivot(index=['arm','seed'],columns='condition',values='macro_auroc')
    offsets=[f'offset{offset:+d}ms' for offset in (-40,-20,0,20,40)]
    robustness['worst_offset_auroc']=robustness[offsets].min(axis=1)
    robustness['matched_offset_drop']=robustness['offset+0ms']-robustness['worst_offset_auroc']
    for stress in ('gaussian_0.02mv','wander_0.05mv'):
        robustness[stress+'_drop']=robustness['clean']-robustness[stress]
    robustness=robustness.reset_index()
    overlap=[]
    for seed in SEEDS:
        reference=arrays['base',seed]
        for arm in ('bigru','bigru_dropout'):
            p=arrays[arm,seed]
            for c,label in enumerate(CLASSES):
                correct_a=(reference[:,c]>=.5)==y0[:,c]
                correct_b=(p[:,c]>=.5)==y0[:,c]
                overlap.append(dict(arm=arm,seed=seed,diagnostic=label,
                    residual_correlation=float(np.corrcoef(reference[:,c]-y0[:,c],p[:,c]-y0[:,c])[0,1]),
                    A_only_correct=int((correct_a & ~correct_b).sum()),
                    candidate_only_correct=int((~correct_a & correct_b).sum()),
                    both_wrong=int((~correct_a & ~correct_b).sum())))
    summary=table.groupby('arm')[['macro_auroc','macro_ap','fmax','parameters','training_seconds']].agg(['mean','std'])
    boots,changes=[],[]
    for candidate,control in CONTRASTS:
        p=np.asarray([[arrays[control,s],arrays[candidate,s]] for s in SEEDS])
        boot,change=paired_bootstrap(y0,p,frame0.patient_id.to_numpy())
        boots.append(boot.assign(candidate=candidate,control=control))
        changes.append(change.assign(candidate=candidate,control=control))
    changes=pd.concat(changes,ignore_index=True)
    bootstrap=pd.concat(boots,ignore_index=True)
    decisions={arm:decision(changes.loc[changes.candidate.eq(arm)],arm=='grid')
               for arm in ('ema','gelu','detrend','wander','noise','grid','bigru_dropout')}
    selected_gru='bigru_dropout' if decisions['bigru_dropout']['eligible'] else 'bigru'
    selected=['base',selected_gru]+[a for a in ('ema','gelu','detrend','wander','noise','grid') if decisions[a]['eligible']]
    new_trajectories=table.loc[~table.reused & table.arm.ne('base')]
    assert len(new_trajectories)==21
    analysis_environment=dict(python=platform.python_version(),torch=str(torch.__version__),
        numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,cpu_threads=4)
    frozen=dict(protocol=PROTOCOL,source_commit=record['git_commit'],analysis_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                execution_environment={k:record[k] for k in ('torch','device','workers','precision')},
                analysis_environment=analysis_environment,
                cohort=dict(validation_fold=8,train_folds=list(range(1,8)),records=len(y0),
                            patients=int(frame0.patient_id.nunique()),classes=CLASSES),
                new_training=dict(trajectories=21,shared_seconds=float(new_trajectories.training_seconds.sum()),
                    reused_checkpoints=9,total_audited_checkpoints=33,ema_online_counted_once=True),
                evidence_bundle=folder.relative_to(ROOT).as_posix(),ensembles_evaluated=False,test_evaluated=False,
                selected=selected,selected_recurrent_version=selected_gru,decisions=decisions,
                rejected_recurrent_version='bigru' if selected_gru=='bigru_dropout' else 'bigru_dropout',
                auxiliary_policy=dict(name='fixed_three_crop',role='reserve_for_robustness_comparison',
                    offsets_ms=[-20,0,20],aggregation='equal_probability_average',forwards=3,
                    token_population='same_tokens_safe_for_offsets_minus40_to_plus40_ms',
                    evaluated_here=False,evidence='experiments/active/crop_average/RESULTS.md'),
                checkpoint_selection='own_minimum_unweighted_validation_BCE',
                historical_registry=dict(path='reports/CANDIDATES.md',
                    status='other_historical_directions_excluded_from_first_combination; baseline_models_remain_references'),
                candidates={arm:dict(role='reference' if arm=='base' else 'standalone' if arm==selected_gru else 'component',
                                    recipe=recipe(states[arm,42]),evidence=[e for e in entries if e['arm']==arm]) for arm in selected},
                excluded_from_first_combination=[a for a in ('ema','gelu','detrend','wander','noise','grid') if a not in selected])
    assign_priorities(frozen)
    for name,data in (('per_seed.csv',table),('model_summary.csv',summary),('conditions.csv',condition_table),
                       ('robustness.csv',robustness),
                       ('recurrent_error_overlap.csv',pd.DataFrame(overlap)),
                       ('mean_deltas.csv',changes),('bootstrap.csv',bootstrap)):
        data.to_csv(out/name,index=name=='model_summary.csv')
    (out/'verification.json').write_text(json.dumps(dict(protocol=PROTOCOL,analysis_environment=analysis_environment,
        checks=checks,distinct_initializations=initial_states,baseline_reproduction=baseline),indent=2),encoding='utf-8')
    (out/'FROZEN_CANDIDATES.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    tables=Path(__file__).parent/'tables';tables.mkdir(exist_ok=True)
    for path in out.iterdir():
        if path.is_file():
            target=Path(__file__).parent/path.name if path.name=='FROZEN_CANDIDATES.json' else tables/path.name
            target.write_bytes(path.read_bytes())
    print(summary.to_string())
    print(changes.loc[changes.metric.isin(['macro_auroc','macro_ap'])].to_string(index=False))
    print('Frozen shortlist:',selected)


if __name__=='__main__':main()
