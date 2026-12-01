"""Same-beat VICReg initialization; downstream model remains the original classifier."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ecg.beat.models import ApproachAModel, BeatEncoder
from experiments.active.encoder_depth.model import configure_precision, PRECISION

MODEL_NAMES=('beat-latent-control','beat-latent-vicreg')
KEYS=('control','vicreg')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
ENCODER_PREFIX='local.encoder.'
PRETRAIN_FILE='vicreg_beat_encoder_qrs-v1_seed42.pt'
PROTOCOL='same_beat_vicreg_internal8_v1'
CONFIG=dict(protocol=PROTOCOL,epochs=20,seed=42,batch_size=128,lr=1e-3,weight_decay=.01,
            train_folds=list(range(1,8)),validation_fold=8,selection='last_fixed_epoch',
            sampling='one_uniform_valid_beat_per_record_per_iteration',crop_samples=4,
            projector=[128,256,128],invariance_weight=25.,variance_weight=25.,covariance_weight=1.,
            variance_target=1.,variance_epsilon=1e-4,precision=PRECISION)


class LatentModel(ApproachAModel):
    def __init__(self,name):
        if name not in MODEL_NAMES:raise ValueError(name)
        super().__init__('beat-class-attention-jitter')
        self.name=name


class LatentEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=BeatEncoder()
        self.projector=nn.Sequential(nn.Linear(128,256),nn.BatchNorm1d(256),nn.ReLU(),
                                     nn.Linear(256,128,bias=False))

    def forward(self,x):
        return self.projector(self.encoder.features(x))


def sample_pair(batch):
    """Both crops use the same valid token; labels and heart-rate weights are absent."""
    mask=batch['beat_mask']
    rows=mask.any(1).nonzero(as_tuple=True)[0]
    if not len(rows):return batch['beats'][:0,0],batch['beats2'][:0,0]
    choice=torch.multinomial(mask[rows].float(),1).squeeze(1)
    return batch['beats'][rows,choice],batch['beats2'][rows,choice]


def vicreg_loss(first,second):
    if first.shape!=second.shape or first.ndim!=2 or len(first)<2:
        raise ValueError('VICReg needs paired embeddings from at least two records')
    invariance=F.mse_loss(first,second)
    a,b=first-first.mean(0),second-second.mean(0)
    std_a=(a.var(0)+CONFIG['variance_epsilon']).sqrt()
    std_b=(b.var(0)+CONFIG['variance_epsilon']).sqrt()
    variance=(F.relu(1-std_a).mean()+F.relu(1-std_b).mean())/2
    cov_a,cov_b=a.T@a/(len(a)-1),b.T@b/(len(b)-1)
    off=~torch.eye(first.shape[1],dtype=torch.bool,device=first.device)
    covariance=(cov_a[off].square().sum()+cov_b[off].square().sum())/first.shape[1]
    loss=25*invariance+25*variance+covariance
    return loss,dict(invariance=invariance,variance=variance,covariance=covariance,
                     mean_std=(std_a.mean()+std_b.mean())/2)


def train_id_hash(frame):
    if not len(frame) or not frame.index.is_unique or not frame.strat_fold.between(1,7).all():
        raise ValueError('VICReg requires unique train folds 1-7 only')
    return hashlib.sha256(np.asarray(frame.index,dtype='<i8').tobytes()).hexdigest()


def validate_pretraining(state):
    if state.get('config')!=CONFIG or state.get('epochs_completed')!=20:
        raise ValueError('Wrong or incomplete latent pretraining protocol')
    history=state['history']
    if [h['epoch'] for h in history]!=list(range(1,21)):
        raise ValueError('Incomplete latent pretraining history')
    for h in history:
        if not all(np.isfinite(h[k]) and h[k]>=0 for k in ('loss','invariance','variance','covariance','mean_std')):
            raise ValueError('Invalid latent training loss')
        if not np.isclose(h['loss'],25*h['invariance']+25*h['variance']+h['covariance'],rtol=1e-5):
            raise ValueError('Latent loss components disagree')


def initialize_encoder(model,name,path,dataset,manifest,qrs_sha):
    if name==MODEL_NAMES[0]:
        if path is not None:raise ValueError('The random control cannot load pretrained weights')
        return dict(method='random',checkpoint_sha256=None,training_seconds=0.)
    if path is None:raise ValueError('VICReg requires an encoder checkpoint')
    state=torch.load(path,map_location='cpu')
    validate_pretraining(state)
    expected=dict(normalization=dataset.normalization,qrs_manifest=manifest,qrs_cache_sha256=qrs_sha,
                  train_id_sha256=train_id_hash(dataset.frame),train_records=len(dataset.frame))
    for key,value in expected.items():
        if state.get(key)!=value:raise ValueError(f'Pretraining input mismatch: {key}')
    model.local.encoder.load_state_dict(state['encoder'],strict=True)
    for module in model.local.encoder.modules():
        if isinstance(module,nn.BatchNorm1d):module.reset_running_stats()
    return dict(method='same_beat_vicreg',checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                config=state['config'],training_seconds=state['training_seconds'],bn_reset=True,
                train_records=state['train_records'],train_id_sha256=state['train_id_sha256'])
