"""Run matched study arms, validation and alignment checks."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ecg.beat.cache import ROOT, PEAK_FILE
from ecg.beat.consistency import MODEL_NAMES
from ecg.beat.summarize_study import validate_run, checkpoint_stem
from ecg.paths import checkpoint_dir, experiment_dir


def training_commands(data_dir, cache_dir, output_dir, num_workers=0, study='consistency', validation_fold=8, seed=42, decay_study=False):
    names=MODEL_NAMES
    if study=='readout':
        from experiments.archive.coarse_readout.model import MODEL_NAMES as names
    elif study=='pretrain':
        from experiments.active.masked_pretraining.model import MODEL_NAMES as names, PRETRAIN_FILE
    elif study=='template':
        from experiments.active.template_morphology.model import MODEL_NAMES as names
    elif study=='quant':
        from experiments.active.quantitative_features.model import MODEL_NAMES as names
    elif study=='rank':
        from experiments.active.ranking_loss.model import MODEL_NAMES as names
    elif study=='balance':
        from experiments.active.class_balance.model import MODEL_NAMES as names
    elif study=='experts':
        from experiments.active.morphology_experts.model import MODEL_NAMES as names
    elif study=='mix':
        from experiments.active.representation_mixup.model import MODEL_NAMES as names
    elif study=='pool':
        from experiments.active.pooling_shrinkage.model import MODEL_NAMES as names
    elif study=='width':
        from experiments.active.encoder_capacity.model import MODEL_NAMES as names
    elif study=='grid':
        from experiments.active.sampling_grid.model import MODEL_NAMES as names
    elif study=='head':
        from experiments.active.nonlinear_readout.model import MODEL_NAMES as names
    elif study=='context':
        from experiments.active.extended_context.model import MODEL_NAMES as names
    elif study=='combo':
        from experiments.active.residual_ema.model import MODEL_NAMES as names
    elif study=='alias':
        from experiments.active.anti_alias.model import MODEL_NAMES as names
    elif study=='depth':
        from experiments.active.encoder_depth.model import MODEL_NAMES as names
    elif study=='hz':
        from experiments.active.input_resolution.model import MODEL_NAMES as names
    elif study=='ssl':
        from experiments.active.latent_pretraining.model import MODEL_NAMES as names, PRETRAIN_FILE
    elif study=='confidence':
        from experiments.active.annotation_weighting.model import MODEL_NAMES as names
    elif study=='curve':
        from experiments.active.data_scaling.model import MODEL_NAMES as names
    elif study=='sam':
        from experiments.active.sharpness.model import MODEL_NAMES as names
    elif study=='wander':
        from experiments.active.baseline_wander.model import MODEL_NAMES as names
    elif study=='noise':
        from experiments.active.signal_noise.model import MODEL_NAMES as names
    elif study=='asl':
        from experiments.active.asymmetric_loss.model import MODEL_NAMES as names
    elif study=='ema':
        from experiments.active.weight_averaging.model import MODEL_NAMES as names
        if decay_study:
            from experiments.active.weight_averaging.model import DECAY_MODEL_NAMES as names
    commands=[[sys.executable,'-u',str(experiment_dir(study)/'train.py'),
             '--model',name,'--data-dir',str(data_dir),'--cache-dir',str(cache_dir),
             '--output-dir',str(output_dir),'--epochs','40','--patience','5',
             '--batch-size','128','--num-workers',str(num_workers),'--lr','0.0003','--seed',str(seed)]
            for name in names]
    if study in ('pretrain','ssl'):
        commands[1].extend(['--encoder-checkpoint',str(Path(output_dir)/PRETRAIN_FILE)])
    if study in ('quant', 'rank', 'ema', 'balance', 'head', 'context', 'combo', 'alias', 'depth', 'hz', 'asl', 'ssl', 'noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
        for command in commands:
            command.extend(['--validation-fold',str(validation_fold)])
            if decay_study:
                command.append('--decay-study')
    if study=='curve':
        for command in commands:command[command.index('--patience')+1]='41'
    return commands


def main(study='consistency'):
    names,protocol=MODEL_NAMES,'crop_consistency_v1'
    if study=='readout':
        from experiments.archive.coarse_readout.model import MODEL_NAMES as names
        protocol='coarse_readout_v1'
    elif study=='pretrain':
        from experiments.active.masked_pretraining.model import MODEL_NAMES as names, PRETRAIN_FILE, validate_pretraining
        protocol='masked_initialization_v1'
    elif study=='template':
        from experiments.active.template_morphology.model import MODEL_NAMES as names
        protocol='template_morphology_v1'
    elif study=='quant':
        from experiments.active.quantitative_features.model import MODEL_NAMES as names
        protocol='quantitative_features_internal8_v1'
    elif study=='rank':
        from experiments.active.ranking_loss.model import MODEL_NAMES as names
        protocol='ranking_internal8_v1'
    elif study=='balance':
        from experiments.active.class_balance.model import MODEL_NAMES as names, PROTOCOL
        protocol=PROTOCOL
    elif study=='head':
        from experiments.active.nonlinear_readout.model import MODEL_NAMES as names, PROTOCOL
        protocol=PROTOCOL
    elif study=='context':
        from experiments.active.extended_context.model import MODEL_NAMES as names, PROTOCOL
        protocol=PROTOCOL
    elif study=='combo':
        from experiments.active.residual_ema.model import MODEL_NAMES as names, PROTOCOL
        protocol=PROTOCOL
    elif study=='alias':
        from experiments.active.anti_alias.model import MODEL_NAMES as names, PROTOCOL
        protocol=PROTOCOL
    elif study=='depth':
        from experiments.active.encoder_depth.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='hz':
        from experiments.active.input_resolution.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='ssl':
        from experiments.active.latent_pretraining.model import MODEL_NAMES as names, PRETRAIN_FILE, validate_pretraining, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='experts':
        from experiments.active.morphology_experts.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='mix':
        from experiments.active.representation_mixup.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='pool':
        from experiments.active.pooling_shrinkage.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='width':
        from experiments.active.encoder_capacity.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='grid':
        from experiments.active.sampling_grid.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='confidence':
        from experiments.active.annotation_weighting.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='curve':
        from experiments.active.data_scaling.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='sam':
        from experiments.active.sharpness.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='wander':
        from experiments.active.baseline_wander.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='noise':
        from experiments.active.signal_noise.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='asl':
        from experiments.active.asymmetric_loss.model import MODEL_NAMES as names, PROTOCOL, configure_precision, PRECISION
        protocol=PROTOCOL
        configure_precision()
    elif study=='ema':
        from experiments.active.weight_averaging.model import MODEL_NAMES as names
        protocol='same_trajectory_ema_internal8_v1'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    parser.add_argument('--output-dir',type=Path,default=checkpoint_dir(study))
    parser.add_argument('--num-workers',type=int,default=0,help='Use 2 on the GPU server or Colab')
    if study in ('quant', 'rank', 'ema', 'balance', 'head', 'context', 'combo', 'alias', 'depth', 'hz', 'asl', 'ssl', 'noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
        parser.add_argument('--validation-fold',type=int,choices=(8,) if study in ('balance','head','context','combo','alias','depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width') else (8,9),default=8)
    if study in ('rank','ema','combo','noise','wander','pool'):
        parser.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    if study=='ema':
        parser.add_argument('--decay-study',action='store_true')
    args=parser.parse_args()
    decay_study=getattr(args,'decay_study',False)
    if study=='ema':
        from experiments.active.weight_averaging.model import averaging_settings
        if decay_study:
            if args.validation_fold!=8:
                parser.error('Decay comparisons are restricted to internal fold 8')
            from experiments.active.weight_averaging.model import DECAY_MODEL_NAMES as names
        protocol=averaging_settings(names[0],args.validation_fold,decay_study)['protocol']
    seed=getattr(args,'seed',42)
    if study=='quant':
        from experiments.active.quantitative_features.data import PROTOCOLS
        protocol=PROTOCOLS[args.validation_fold]
    elif study=='rank':
        from experiments.active.ranking_loss.model import PROTOCOLS
        protocol=PROTOCOLS[args.validation_fold]
    if args.num_workers<0:
        parser.error('num-workers must be non-negative')
    args.data_dir,args.cache_dir,args.output_dir=(p.resolve() for p in (args.data_dir,args.cache_dir,args.output_dir))
    environment=dict(protocol=protocol,
        git_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        threads=4,workers=args.num_workers,data_dir=str(args.data_dir),cache_dir=str(args.cache_dir),
        qrs_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest())
    if study in ('rank','ema','balance','head','context','combo','alias','depth','noise','wander','pool'):
        environment['seed']=seed
    if study in ('depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
        environment['precision']=PRECISION.copy()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    env_path=args.output_dir/'environment.json'
    if env_path.exists() and json.loads(env_path.read_text())!=environment:
        raise ValueError('Environment changed: use a new output folder for BOTH runs')
    env_path.write_text(json.dumps(environment,indent=2),encoding='utf-8')
    print('Training environment:',environment,flush=True)
    if study in ('pretrain','ssl'):
        source=args.output_dir/PRETRAIN_FILE
        if not source.exists():
            subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'pretrain.py'),
                '--data-dir',str(args.data_dir),'--cache-dir',str(args.cache_dir),
                '--output-dir',str(args.output_dir),'--num-workers',str(args.num_workers)],check=True,cwd=ROOT)
        state=torch.load(source,map_location='cpu')
        validate_pretraining(state)
        if (state['qrs_cache_sha256']!=environment['qrs_sha256'] or state['num_workers']!=args.num_workers
                or state['torch_version']!=str(torch.__version__)
                or state['device']!=('cuda' if torch.cuda.is_available() else 'cpu')):
            raise ValueError('Pretraining uses a different cache or execution environment')
        source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
        print('Pretrained encoder ready:',source,flush=True)
    for i,(name,command) in enumerate(zip(names,training_commands(
            args.data_dir,args.cache_dir,args.output_dir,args.num_workers,study,getattr(args,'validation_fold',8),seed,decay_study)),start=1):
        print(f'Model {i}/{len(names)}: {name}',flush=True)
        stem=checkpoint_stem(name,study,seed)
        checkpoint=args.output_dir/(stem+'.pt')
        # Interrupted epochs are restarted; optimizer/RNG resume is not implemented.
        if checkpoint.exists():
            report=args.output_dir/(stem+'_validation')/'run.json'
            if not report.exists():
                raise ValueError('Incomplete export: inspect checkpoint or use a fresh output folder')
            run=json.loads(report.read_text())
            validate_run(run,name,study,seed)
            if study=='quant' and run['quantitative']['validation_fold']!=args.validation_fold:
                raise ValueError('Existing run belongs to a different validation fold')
            if study=='rank' and run['ranking']['validation_fold']!=args.validation_fold:
                raise ValueError('Existing run belongs to a different validation fold')
            if study=='ema' and run['averaging']!=averaging_settings(name,args.validation_fold,decay_study):
                raise ValueError('Existing run belongs to a different EMA fold or decay comparison')
            if study in ('pretrain','ssl') and name==names[1] and run['pretraining']['checkpoint_sha256']!=source_sha:
                raise ValueError('Existing fine-tuning run used a different pretrained encoder')
            if (run['num_workers']!=args.num_workers or run['torch_version']!=str(torch.__version__)
                    or run['device']!=('cuda' if torch.cuda.is_available() else 'cpu')):
                raise ValueError('Existing run uses different execution settings')
            print('Already complete:',name,flush=True)
        else:
            if study=='ema' and i>1:
                raise ValueError('Incomplete paired EMA export; use a fresh output folder')
            if study=='combo' and i%2==0:
                raise ValueError('Incomplete factorial EMA pair; use a fresh output folder')
            subprocess.run(command,check=True,cwd=ROOT)
        subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'check.py'),
            '--checkpoint',str(checkpoint),'--data-dir',str(args.data_dir),'--cache-dir',str(args.cache_dir),
            '--output-dir',str(args.output_dir/(stem+'_alignment'))],check=True,cwd=ROOT)
    seed_args=['--seed',str(seed)] if study in ('rank','ema','combo','noise','wander','pool') else []
    if decay_study:
        seed_args.append('--decay-study')
    subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'summarize.py'),
        '--checkpoint-dir',str(args.output_dir),'--data-dir',str(args.data_dir),*seed_args],check=True,cwd=ROOT)


if __name__=='__main__':
    main()
