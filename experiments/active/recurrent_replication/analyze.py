"""Three-seed standalone comparison; probabilities are never ensembled."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.analysis import binary_scores
from ecg.beat.evaluate import score_predictions
from ecg.beat.reproduce_study import seed_patient_bootstrap
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.global_architectures.model import arm_name, make_model, PROTOCOL as MODEL_PROTOCOL
from experiments.active.global_architectures.data import prepare, loaders
from experiments.active.global_architectures.train import TRAINING, predict
from experiments.active.global_architectures.analyze import load_checkpoint, read_prediction
from experiments.active.recurrent_replication.run import PROTOCOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    args = parser.parse_args()
    folder = args.checkpoint_dir.resolve()
    record = json.loads((folder/'reproduction.json').read_text())
    if record['protocol'] != PROTOCOL or record['seeds'] != [42,43,44] or record['fixed_lr'] != .001:
        raise ValueError('Wrong replication protocol')
    for path, digest in record['reference_files'].items():
        if hashlib.sha256((folder/'seed42'/path).read_bytes()).hexdigest() != digest:
            raise ValueError('Reused seed42 bytes differ')
    datasets, frame, y, cohort = prepare(ROOT/'data/ptb-xl/1.0.3', ROOT/'data/cache', record['cohort']['normalization'])
    if cohort != record['cohort']:
        raise ValueError('Replication cohort differs')
    torch.set_num_threads(4)
    configure_precision()
    loader = loaders(datasets, 0)['val']
    rows, checks, classes, arrays, a_arrays, initializations = [], [], [], [], [], []
    stress_arrays = {stress:[] for stress in ('gaussian_0.02mv','wander_0.05mv')}
    stress_rows = []
    for seed in record['seeds']:
        part = folder/f'seed{seed}'
        seed_predictions, states = [], []
        per_stress = {key:[] for key in stress_arrays}
        for name in ('cnn','bigru'):
            arm = arm_name(name,.001,seed)
            path = part/(arm+'.pt')
            run = json.loads((part/(arm+'_validation')/'run.json').read_text())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != run['checkpoint_sha256']:
                raise ValueError('Checkpoint digest differs')
            state = load_checkpoint(path)
            if state['seed'] != seed or state['model_name'] != name or state['learning_rate'] != .001 or state['protocol'] != MODEL_PROTOCOL or state['training'] != dict(TRAINING,seed=seed):
                raise ValueError('Changed seed/model/training configuration')
            for field,value in cohort.items():
                if state[field] != value:
                    raise ValueError('Checkpoint cohort differs: '+field)
            model = make_model(name).eval()
            model.load_state_dict(state['model'])
            truth,replay,loss = predict(model,loader,torch.device('cpu'),f'{seed}/{name} CPU replay')
            saved = read_prediction(part/(arm+'_validation')/'validation_predictions.csv',frame,y)
            np.testing.assert_array_equal(truth,y)
            np.testing.assert_allclose(replay,saved,rtol=0,atol=2e-5)
            losses = [h['val_loss'] for h in state['history']]
            np.testing.assert_allclose(loss,min(losses),rtol=0,atol=2e-6)
            if state['best_epoch'] != int(np.argmin(losses))+1:
                raise ValueError('Wrong best epoch')
            scores = score_predictions(y,saved)
            for key,value in scores.items():
                np.testing.assert_allclose(value,run['validation'][key],rtol=0,atol=1e-7)
            rows.append(dict(seed=seed,model=name,reused=seed==42,training_seconds=state['training_seconds'],
                             best_epoch=state['best_epoch'],epochs=len(losses),**scores))
            for c,label in enumerate(CLASSES):
                classes.append(dict(seed=seed,model=name,diagnostic=label,**binary_scores(y[:,c],saved[:,c])))
            checks.append(dict(seed=seed,model=name,checkpoint_sha256=digest,cpu_max_probability_error=float(np.abs(replay-saved).max())))
            seed_predictions.append(saved)
            states.append(state)
            for stress in stress_arrays:
                p = read_prediction(part/(arm+'_'+stress+'.csv'),frame,y)
                per_stress[stress].append(p)
                stress_rows.append(dict(seed=seed,model=name,stress=stress,**score_predictions(y,p)))
        for key in ('initial_stem_sha256','initial_head_sha256'):
            if states[0][key] != states[1][key]:
                raise ValueError('Within-seed shared initialization differs')
        initializations.append(states[0]['initial_state_sha256'])
        arrays.append(seed_predictions)
        for stress in stress_arrays:
            stress_arrays[stress].append(per_stress[stress])
        anchor = ROOT/f'checkpoints/active/pooling_shrinkage/20261201T064900Z/seed{seed}/pool_beat-pool-control_qrs-v1_seed{seed}_validation'
        a_run = json.loads((anchor/'run.json').read_text())
        if a_run['validation_split'] != 'fold8' or a_run['normalization'] != cohort['normalization'] or a_run['seed'] != seed:
            raise ValueError('Saved A reference is not comparable')
        a = read_prediction(anchor/'validation_predictions.csv',frame,y)
        rows.append(dict(seed=seed,model='A_JS',reused=True,training_seconds=a_run['training_seconds'],
                         best_epoch=a_run['best_epoch'],epochs=len(a_run['history']),**score_predictions(y,a)))
        a_arrays.append([a,seed_predictions[1]])
    if len(set(initializations)) != 3:
        raise ValueError('Seeds did not change initialization')
    patients = frame.patient_id.to_numpy()
    bootstrap = seed_patient_bootstrap(y,np.asarray(arrays),patients,repetitions=1000).assign(contrast='bigru minus cnn')
    a_bootstrap = seed_patient_bootstrap(y,np.asarray(a_arrays),patients,repetitions=1000).assign(contrast='bigru minus A_JS')
    stress_bootstrap = pd.concat([seed_patient_bootstrap(y,np.asarray(values),patients,repetitions=1000).assign(stress=stress)
                                 for stress,values in stress_arrays.items()])
    table = pd.DataFrame(rows)
    changes = []
    for reference in ('cnn','A_JS'):
        for metric in ('macro_auroc','macro_ap','fmax'):
            diff = table.pivot(index='seed',columns='model',values=metric)['bigru']-table.pivot(index='seed',columns='model',values=metric)[reference]
            changes.append(dict(contrast='bigru minus '+reference,metric=metric,mean_delta=float(diff.mean()),
                                positive_seeds=int((diff>0).sum()),new_seeds_mean_delta=float(diff.loc[[43,44]].mean()),
                                seed_sd=float(diff.std(ddof=1))))
    out = ROOT/'outputs/active/recurrent_replication'/folder.name
    out.mkdir(parents=True,exist_ok=True)
    outputs = {'per_seed.csv':table,'mean_deltas.csv':pd.DataFrame(changes),'per_class.csv':pd.DataFrame(classes),
               'bootstrap.csv':pd.concat([bootstrap,a_bootstrap]),'stress_metrics.csv':pd.DataFrame(stress_rows),
               'stress_bootstrap.csv':stress_bootstrap}
    for name,data in outputs.items():
        data.to_csv(out/name,index=False)
    (out/'verification.json').write_text(json.dumps(dict(protocol=PROTOCOL,checks=checks,cohort=cohort,
         independent_new_fits=4,ensembling=False),indent=2),encoding='utf-8')
    tables = Path(__file__).parent/'tables'
    tables.mkdir(exist_ok=True)
    for path in out.iterdir():
        if path.is_file():
            (tables/path.name).write_bytes(path.read_bytes())
    print(table.to_string(index=False))
    print(pd.DataFrame(changes).to_string(index=False))
    print(pd.concat([bootstrap,a_bootstrap]).to_string(index=False))


if __name__ == '__main__':
    main()
