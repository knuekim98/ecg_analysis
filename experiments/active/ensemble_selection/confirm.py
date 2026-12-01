"""Open fold9 only after committing the OOF decision; fixed fallback, no parameter search."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
import scipy
import sklearn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from ecg.beat.cache import ROOT,CLASSES
from ecg.beat.preprocessing import collate_records
from experiments.active.global_architectures.analyze import load_checkpoint,read_prediction
from experiments.active.candidate_finalization.specs import make_model
from experiments.active.encoder_depth.model import PRECISION
from experiments.active.ensemble_selection.data import Cohort
from experiments.active.ensemble_selection.train import predict as base_predict
from experiments.active.ensemble_selection.combine import fit,predict
from experiments.active.ensemble_selection.analyze_oof import meta_crossfit
from experiments.active.ensemble_selection.metrics import sample_fmax,thresholds,threshold_metrics
from experiments.active.ensemble_selection.screen import metrics
from experiments.active.normalization_context.model import InputTransform
from experiments.active.normalization_context.run import CorrectedShiftedValidation
from experiments.active.sampling_grid.data import ShiftedGrid

HERE=Path(__file__).resolve().parent
CONDITIONS=('clean','cpu_clean','gaussian_0.02mv','wander_0.05mv','offset-40ms','offset-20ms','offset+0ms','offset+20ms','offset+40ms')


def choose_confirmation(table,ordered):
    values=table.set_index('name');ref=values.loc['ema_reference']
    for name in ordered:
        row=values.loc[name]
        if row.macro_auroc>=ref.macro_auroc-1e-12 and row.macro_ap>=ref.macro_ap-.001 and all(row[c+'_auroc']>=ref[c+'_auroc']-.003 for c in CLASSES):
            return name
    raise ValueError('EMA fallback must be in the candidate list')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    args=parser.parse_args();folder=args.checkpoint_dir.resolve()
    relative=(HERE/'OOF_DECISION.json').relative_to(ROOT).as_posix()
    if not subprocess.check_output(['git','ls-files',relative],text=True).strip():raise ValueError('Commit OOF decision first')
    subprocess.run(['git','diff','--exit-code','HEAD','--',relative],check=True)
    decision=json.loads((HERE/'OOF_DECISION.json').read_text());study=json.loads((folder/'study.json').read_text())
    if decision['fold9_opened'] or decision['evidence_bundle']!=folder.relative_to(ROOT).as_posix() or study['completed_fits']!=44:
        raise ValueError('Wrong or incomplete source study')
    torch.set_num_threads(4);cohort=Cohort(ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache')
    entries=[e for e in study['entries'] if e['stage']=='confirmation'];families=decision['families'];seeds=decision['selection']['seeds']
    if len(entries)!=len(seeds)*(len(families)+1) or {(e['arm'],e['seed']) for e in entries}!={(a,s) for a in families+['base'] for s in seeds}:
        raise ValueError('Incomplete confirmation panel')
    arrays={};audits=[];frame0=None
    for e in tqdm(entries,desc='Confirmation CPU audit and conditions',mininterval=1):
        arm,seed=e['arm'],e['seed'];path=folder/e['checkpoint'];state=load_checkpoint(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=e['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        if (state['train_folds']!=list(range(1,9)) or state['evaluation_folds']!=[9] or state['classes']!=CLASSES
                or state['seed']!=seed or state['precision']!=PRECISION):
            raise ValueError('Wrong confirmation training cohort')
        expected=decision['selection']['base_reference_epochs'] if arm=='base' else decision['selection']['fixed_epochs'][arm]
        if state['epochs']!=expected or any('val_loss' in h for h in state['history']):
            raise ValueError('Wrong fixed epoch or holdout-based selection')
        loaders,frame,y,info=cohort.prepare(arm,list(range(1,9)),[9],seed,0)
        for k in ('train_ids_sha256','evaluation_ids_sha256','qrs_cache_sha256','qrs_manifest'):
            if state[k]!=info[k]:raise ValueError('Confirmation metadata mismatch')
        np.testing.assert_allclose(state['normalization']['scale_mv'],info['normalization']['scale_mv'],rtol=1e-12,atol=0)
        if frame0 is None:frame0,y0=frame,y
        else:
            np.testing.assert_array_equal(frame.index,frame0.index);np.testing.assert_array_equal(y,y0)
        model=make_model(arm).eval();model.load_state_dict(state['model']);base=loaders['evaluation'].dataset
        p,seconds=base_predict(model,arm,loaders['evaluation'],frame,y,torch.device('cpu'),f'{arm} clean seed{seed}')
        saved=read_prediction(path.with_name(arm+'_predictions.csv'),frame,y)
        np.testing.assert_allclose(p,saved,rtol=0,atol=2e-5);arrays[arm,seed,'clean']=saved
        audits.append(dict(arm=arm,seed=seed,sha256=e['checkpoint_sha256'],initial_sha256=state['initial_state_sha256'],max_probability_error=float(np.abs(p-saved).max()),cpu_seconds=seconds,gpu_seconds=e['prediction_seconds']))
        for condition in CONDITIONS[1:]:
            if condition=='cpu_clean':arrays[arm,seed,condition]=p;continue
            if condition.startswith('offset'):
                if arm=='bigru':arrays[arm,seed,condition]=p;continue
                base.raw_transform=InputTransform(arm)
                offset=int(condition.removeprefix('offset').removesuffix('ms'))//10
                ds=ShiftedGrid(base,offset) if arm=='grid' else CorrectedShiftedValidation(base,offset)
            else:
                ds=base
                if arm=='bigru':base.transform=InputTransform(arm,condition)
                else:base.raw_transform=InputTransform(arm,condition)
            loader=DataLoader(ds,batch_size=128,num_workers=0,collate_fn=None if arm=='bigru' else collate_records)
            arrays[arm,seed,condition],_=base_predict(model,arm,loader,frame,y,torch.device('cpu'),f'{arm} {condition}')
        del model,loaders
    if not pd.DataFrame(audits).groupby('arm').initial_sha256.nunique().eq(len(seeds)).all():
        raise ValueError('Confirmation seeds must have distinct initializations')
    rows=[];seedrows=[];predictions={};conditionrows=[]
    for candidate in decision['candidates']:
        name=candidate['name'];recipe=candidate['recipe'];combiner=candidate['combiner']
        for condition in CONDITIONS:
            per_seed=[]
            for seed in seeds:
                p=np.stack([arrays[a,seed,condition] for a in recipe['families']],axis=1)
                combined=predict(p,combiner);per_seed.append(combined)
                if condition=='clean':seedrows.append(dict(name=name,seed=seed,**metrics(y0,combined),**threshold_metrics(y0,combined,combiner['thresholds'])))
            combined=np.mean(per_seed,axis=0);predictions[name+'__'+condition]=combined
            conditionrows.append(dict(name=name,condition=condition,**metrics(y0,combined)))
            if condition=='clean':rows.append(dict(name=name,forwards=3*len(recipe['families']),**metrics(y0,combined),
                                                   **sample_fmax(y0,combined),**threshold_metrics(y0,combined,combiner['thresholds'])))
    table=pd.DataFrame(rows);selected=choose_confirmation(table,[c['name'] for c in decision['candidates']])
    chosen=next(c for c in decision['candidates'] if c['name']==selected)
    out=ROOT/'outputs/active/ensemble_selection'/folder.name
    np.savez_compressed(out/'confirmation_predictions.npz',ecg_id=frame0.index.to_numpy(),patient_id=frame0.patient_id.to_numpy(),y=y0,
                        **predictions,**{f'base_{a}_seed{s}':arrays[a,s,'clean'] for a in families+['base'] for s in seeds})
    table.to_csv(HERE/'tables/confirmation_metrics.csv',index=False);pd.DataFrame(seedrows).to_csv(HERE/'tables/confirmation_seeds.csv',index=False)
    pd.DataFrame(conditionrows).to_csv(HERE/'tables/confirmation_conditions.csv',index=False)
    (HERE/'tables/confirmation_audit.json').write_text(json.dumps(audits,indent=2))
    # The recipe is fixed now. Refit only its already chosen combiner algorithm on OOF1-9.
    oof=np.load(out/'oof_predictions.npz');recipe=chosen['recipe']
    p8=np.stack([oof['base_'+a] for a in recipe['families']],axis=1)
    p9=np.stack([arrays[a,42,'clean'] for a in recipe['families']],axis=1)
    p=np.concatenate([p8,p9]);y=np.concatenate([oof['y'],y0]);patients=np.concatenate([oof['patient_id'],frame0.patient_id.to_numpy()])
    if set(oof['patient_id'])&set(frame0.patient_id):raise ValueError('Fold9 patient overlap')
    cross,cuts,_=meta_crossfit(p,y,patients,recipe)
    final_combiner=fit(p,y,recipe['method'],recipe.get('ridge',.01),recipe.get('c',.1));final_combiner['thresholds']=thresholds(y,cross)
    ema_p=np.concatenate([oof['base_ema'],arrays['ema',42,'clean']]);base_p=np.concatenate([oof['base_base'],arrays['base',42,'clean']])
    reference=fit(ema_p[:,None,:],y,'probability');reference['thresholds']=thresholds(y,ema_p)
    base_reference=fit(base_p[:,None,:],y,'probability');base_reference['thresholds']=thresholds(y,base_p)
    final=dict(protocol='final_ensemble_recipe_v1',selected=selected,recipe=recipe,combiner=final_combiner,
               confirmation_source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               confirmation_environment=dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
               ema_reference=reference,base_reference=base_reference,selection=decision['selection'],classes=CLASSES,
               evidence_bundle=decision['evidence_bundle'],decision_sha256=hashlib.sha256((HERE/'OOF_DECISION.json').read_bytes()).hexdigest(),
               final_train_folds=list(range(1,10)),seeds=seeds,meta_fit='out_of_fold_base_predictions_1_to_9',
               meta_oof_train_sizes='folds1-8 rows from7fold base fits; fold9 rows from8fold base fits; all seed42',
               meta_records=len(y),meta_patients=int(len(np.unique(patients))),
               meta_ecg_sha256=hashlib.sha256(np.r_[oof['ecg_id'],frame0.index.to_numpy()].astype('<i8').tobytes()).hexdigest(),
               inference=decision['inference'],test_used=False,
               confirmation_rule=decision['confirmation_rule'],confirmation_scores_apply_to='train1-8 weights and OOF1-8 combiner only')
    (HERE/'FINAL_RECIPE.json').write_bytes(json.dumps(final,indent=2).encode('utf-8'))
    print(table.to_string(index=False));print('FINAL RECIPE:',selected,'No test used.',flush=True)


if __name__=='__main__':main()
