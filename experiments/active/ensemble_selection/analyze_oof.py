"""Choose combiners on OOF1-8 only. This script never opens confirmation prediction files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
import scipy
import sklearn
from sklearn.model_selection import GroupKFold
from tqdm.auto import tqdm
from ecg.beat.cache import ROOT,CLASSES
from experiments.active.global_architectures.analyze import load_checkpoint,read_prediction
from experiments.active.candidate_finalization.specs import make_model
from experiments.active.encoder_depth.model import PRECISION
from experiments.active.ensemble_selection.data import Cohort
from experiments.active.ensemble_selection.train import predict as base_predict
from experiments.active.ensemble_selection.screen import metrics
from experiments.active.ensemble_selection.metrics import sample_fmax,thresholds,threshold_metrics
from experiments.active.ensemble_selection.combine import fit,predict

HERE=Path(__file__).resolve().parent


def menu(families):
    recipes=[dict(name='ema_reference',families=['ema'],method='probability')]
    recipes += [dict(name=a+'_reference',families=[a],method='probability') for a in families if a!='ema']
    for method in ('probability','logit','convex_global','convex_class','stacking','stacking_crossclass'):
        recipes.append(dict(name='all_'+method,families=families,method=method))
    for other in families:
        if other!='ema':recipes.append(dict(name='ema_'+other,families=['ema',other],method='probability'))
    for omitted in families:
        recipes.append(dict(name='without_'+omitted,families=[a for a in families if a!=omitted],method='probability'))
    for method in ('convex_global','convex_class','stacking','stacking_crossclass'):
        for value in ((.01,1.) if method.startswith('stacking') else (.001,.1)):
            recipes.append(dict(name=method+'_sensitivity_'+str(value),families=families,method=method,
                                **({'c':value} if method.startswith('stacking') else {'ridge':value})))
    return recipes


def meta_crossfit(p,y,patients,recipe):
    out=np.empty_like(y,dtype=float);cuts=np.empty_like(y,dtype=float);states=[]
    for train,val in GroupKFold(5).split(p,y,patients):
        if set(patients[train])&set(patients[val]):raise ValueError('Meta patient overlap')
        state=fit(p[train],y[train],recipe['method'],recipe.get('ridge',.01),recipe.get('c',.1))
        state['thresholds']=thresholds(y[train],predict(p[train],state))
        out[val]=predict(p[val],state);cuts[val]=state['thresholds'];states.append(state)
    return out,cuts,states


def select_recipe(table):
    # These practical margins are fixed before OOF/fold9 results, not significance cutoffs.
    eligible=table.loc[table.eligible & ~table.name.str.contains('_sensitivity_')]
    best=eligible.sort_values(['mean_fold_auroc','mean_fold_ap'],ascending=False).iloc[0]
    near=eligible.loc[(eligible.mean_fold_auroc>=best.mean_fold_auroc-.0005)&(eligible.mean_fold_ap>=best.mean_fold_ap-.002)]
    chosen=near.sort_values(['n_families','complexity','mean_fold_auroc'],ascending=[True,True,False]).iloc[0]
    return chosen['name'],best['name']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    args=parser.parse_args();folder=args.checkpoint_dir.resolve();study=json.loads((folder/'study.json').read_text())
    if study['protocol']!='ensemble_oof_and_confirmation_v1' or study['test_used']:raise ValueError('Wrong study')
    families=study['selection']['families'];entries=[e for e in study['entries'] if e['stage']=='oof']
    expected={(a,f) for a in families+['base'] for f in range(1,9)}
    if {(e['arm'],e['evaluation_folds'][0]) for e in entries}!=expected or len(entries)!=len(expected):
        raise ValueError('Incomplete or duplicate OOF models')
    torch.set_num_threads(4);cohort=Cohort(ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache')
    frames=[];arrays={};audits=[]
    for e in tqdm(entries,desc='OOF CPU audit',mininterval=1):
        arm=e['arm'];fold=e['evaluation_folds'][0];path=folder/e['checkpoint']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=e['checkpoint_sha256']:raise ValueError('Weights changed')
        s=load_checkpoint(path)
        if s['classes']!=CLASSES or s['precision']!=PRECISION or s['protocol']!='ensemble_fixed_epoch_v1':
            raise ValueError('Wrong class order, precision, or training protocol')
        if s['train_folds']!=[f for f in range(1,9) if f!=fold] or s['evaluation_folds']!=[fold] or s['seed']!=42:
            raise ValueError('Invalid OOF training population')
        loaders,frame,y,info=cohort.prepare(arm,s['train_folds'],[fold],42,0)
        for key in ('train_ids_sha256','evaluation_ids_sha256','qrs_cache_sha256','qrs_manifest'):
            if s[key]!=info[key]:raise ValueError('OOF cohort/cache mismatch')
        np.testing.assert_allclose(s['normalization']['scale_mv'],info['normalization']['scale_mv'],rtol=1e-12,atol=0)
        epochs=study['selection']['base_reference_epochs'] if arm=='base' else study['selection']['fixed_epochs'][arm]
        if s['epochs']!=epochs:raise ValueError('Holdout-selected or wrong epoch')
        model=make_model(arm).eval();model.load_state_dict(s['model'])
        p,_=base_predict(model,arm,loaders['evaluation'],frame,y,torch.device('cpu'),f'OOF{fold} {arm}')
        saved=read_prediction(path.with_name(arm+'_predictions.csv'),frame,y)
        np.testing.assert_allclose(p,saved,rtol=0,atol=2e-5)
        audits.append(dict(arm=arm,fold=fold,max_probability_error=float(np.abs(p-saved).max()),sha256=e['checkpoint_sha256'],initial_sha256=s['initial_state_sha256']))
        arrays[arm,fold]=saved
        if arm=='ema':frames.append(frame)
        del model,loaders
    if not pd.DataFrame(audits).groupby('arm').initial_sha256.nunique().eq(1).all():
        raise ValueError('Same seed must use the same initialization across OOF folds')
    frame=pd.concat(frames).sort_index();truth=cohort.y[cohort.frame.index.get_indexer(frame.index)]
    if not frame.index.is_unique or set(frame.strat_fold)!=set(range(1,9)):raise ValueError('Bad OOF union')
    probs={a:np.concatenate([arrays[a,f] for f in range(1,9)]) for a in families+['base']}
    # Prediction arrays concatenate fold1..8; put them into canonical ECG order.
    fold_ids=np.concatenate([cohort.frame.index[cohort.frame.strat_fold.eq(f)] for f in range(1,9)])
    order=np.argsort(fold_ids)
    probs={a:p[order] for a,p in probs.items()};np.testing.assert_array_equal(fold_ids[order],frame.index)
    y=truth;rows=[];foldrows=[];predictions={};states={};definitions=menu(families)
    for recipe in tqdm(definitions,desc='OOF combiners',mininterval=1):
        name=recipe['name'];p=np.stack([probs[a] for a in recipe['families']],axis=1)
        pred,cuts,fold_states=meta_crossfit(p,y,frame.patient_id.to_numpy(),recipe)
        states[name]=dict(recipe=recipe,meta_folds=fold_states)
        predictions[name]=pred
        row=dict(name=name,n_families=len(recipe['families']),complexity={'probability':0,'logit':0,'convex_global':1,'convex_class':2,'stacking':3,'stacking_crossclass':4}[recipe['method']],
                 **metrics(y,pred),**sample_fmax(y,pred),**threshold_metrics(y,pred,cuts))
        per=[]
        for f in range(1,9):
            keep=frame.strat_fold.eq(f).to_numpy();values=metrics(y[keep],pred[keep]);per.append(values)
            foldrows.append(dict(name=name,fold=f,**values))
        per=pd.DataFrame(per);row.update(mean_fold_auroc=float(per.macro_auroc.mean()),mean_fold_ap=float(per.macro_ap.mean()),
                                        **{'mean_fold_'+c+'_auroc':float(per[c+'_auroc'].mean()) for c in CLASSES})
        rows.append(row)
    table=pd.DataFrame(rows);reference=table.set_index('name').loc['ema_reference']
    class_cols=['mean_fold_'+c+'_auroc' for c in CLASSES]
    table['eligible']=(table.mean_fold_ap>=reference.mean_fold_ap-.001)&((table[class_cols]-reference[class_cols]).min(axis=1)>-.003)
    selected,best=select_recipe(table)
    frozen=[]
    for name in dict.fromkeys([selected,best,'ema_reference']):
        recipe=next(r for r in definitions if r['name']==name)
        p=np.stack([probs[a] for a in recipe['families']],axis=1)
        state=fit(p,y,recipe['method'],recipe.get('ridge',.01),recipe.get('c',.1))
        # Threshold fitting uses held-out meta predictions, not in-sample meta scores.
        state['thresholds']=thresholds(y,predictions[name])
        frozen.append(dict(name=name,recipe=recipe,combiner=state))
    out=ROOT/'outputs/active/ensemble_selection'/folder.name;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'oof_predictions.npz',ecg_id=frame.index.to_numpy(),patient_id=frame.patient_id.to_numpy(),
                        fold=frame.strat_fold.to_numpy(),y=y,**{'base_'+a:p for a,p in probs.items()},**predictions)
    result=dict(protocol='oof_ensemble_decision_v1',training_source=study['git_commit'],evidence_bundle=folder.relative_to(ROOT).as_posix(),
                analysis_source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                analysis_environment=dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                families=families,selection=study['selection'],default=selected,best_oof=best,candidates=frozen,
                oof_records=len(y),oof_patients=int(frame.patient_id.nunique()),oof_folds=list(range(1,9)),
                inference='combine_families_within_each_seed_then_probability_average_seeds',
                fold9_opened=False,test_used=False,
                confirmation_rule='ordered default, best_oof, EMA: first with AUROC>=EMA, AP>=EMA-.001 and every class AUROC>=EMA-.003; no new tuning')
    tables=HERE/'tables'
    table.to_csv(tables/'oof_metrics.csv',index=False);pd.DataFrame(foldrows).to_csv(tables/'oof_by_fold.csv',index=False)
    (tables/'oof_audit.json').write_text(json.dumps(audits,indent=2))
    (tables/'oof_meta_states.json').write_text(json.dumps(states,indent=2))
    (HERE/'OOF_DECISION.json').write_bytes(json.dumps(result,indent=2).encode('utf-8'))
    print(table[['name','mean_fold_auroc','mean_fold_ap','macro_auroc','macro_ap','eligible']].sort_values('mean_fold_auroc',ascending=False).to_string(index=False))
    print('FROZEN before opening fold9:',selected,'secondary:',best,flush=True)


if __name__=='__main__':main()
