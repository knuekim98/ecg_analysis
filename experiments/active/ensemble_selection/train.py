"""Fixed-epoch base fits: no holdout label, checkpoint selection, or early stopping."""
import gc
import hashlib
import time
import numpy as np
import torch
from tqdm.auto import tqdm
from ecg.beat.cache import CLASSES
from ecg.beat.preprocessing import seed_everything
from ecg.beat.train import epoch_loss
from ecg.beat.check_alignment import predict as beat_predict
from experiments.active.candidate_finalization.specs import make_model
from experiments.active.encoder_depth.model import configure_precision,PRECISION
from experiments.active.global_architectures.train import state_hash,export_predictions,predict as global_predict
from experiments.active.weight_averaging.model import make_average


@torch.inference_mode()
def predict(model,arm,loader,frame,y,device,description):
    if device.type=='cuda':torch.cuda.synchronize()
    started=time.perf_counter()
    if arm=='bigru':truth,p,_=global_predict(model,loader,device,description)
    else:
        p,truth,ids,_=beat_predict(model,loader,device,description)
        np.testing.assert_array_equal(ids,frame.index)
    np.testing.assert_array_equal(truth,y)
    if device.type=='cuda':torch.cuda.synchronize()
    if not np.isfinite(p).all():raise ValueError('Nonfinite model predictions')
    return p,time.perf_counter()-started


def fit(arm,seed,train_folds,evaluation_folds,epochs,base_epochs,cohort,folder,workers):
    folder.mkdir(parents=True,exist_ok=False)
    seed_everything(seed);configure_precision();torch.use_deterministic_algorithms(True)
    device=torch.device('cuda');loaders,frame,y,info=cohort.prepare(arm,train_folds,evaluation_folds,seed,workers)
    model=make_model(arm).to(device);initial=state_hash(model)
    average=make_average(model,.99) if arm=='ema' else None
    lr=.001 if arm=='bigru' else .0003
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    criterion=torch.nn.BCEWithLogitsLoss();history=[];base_state=None
    torch.cuda.synchronize();started=time.perf_counter()
    for epoch in range(1,epochs+1):
        desc=f'{arm} seed{seed} train{train_folds} {epoch}/{epochs}'
        if arm=='bigru':
            model.train();total=count=0
            with tqdm(loaders['train'],desc=desc,leave=False,mininterval=1) as progress:
                for x,labels in progress:
                    optimizer.zero_grad(set_to_none=True)
                    loss=criterion(model(x.to(device)),labels.to(device))
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                    total+=loss.item()*len(labels);count+=len(labels)
                    progress.set_postfix(loss=f'{total/count:.4f}',refresh=False)
            train_loss=total/count
        else:
            with tqdm(total=len(loaders['train']),desc=desc,leave=False,mininterval=1) as progress:
                train_loss=epoch_loss(model,loaders['train'],device,criterion,optimizer,progress,
                                      metric_name='train',consistency_weight=1.,averaged_model=average)
        history.append(dict(epoch=epoch,train_loss=train_loss))
        if arm=='ema' and epoch==base_epochs:
            base_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f'{desc}: loss={train_loss:.6f}; fixed epoch, no validation selection',flush=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    state=dict(protocol='ensemble_fixed_epoch_v1',arm=arm,seed=seed,classes=CLASSES,**info,
               epochs=epochs,epoch_selection='frozen_previous_3seed_median_not_this_holdout',history=history,
               model=(average.module if average is not None else model).cpu().state_dict(),
               precision=PRECISION,initial_state_sha256=initial,training_seconds=seconds,
               lr=lr,weight_decay=.01,batch_size=128,consistency_weight=None if arm=='bigru' else 1.,
               ema_decay=.99 if average is not None else None,parameters=sum(p.numel() for p in model.parameters()))
    entries=[]
    for name,weights in [(arm,state['model'])]+([('base',base_state)] if base_state is not None else []):
        saved={**state,'arm':name,'model':weights,'epochs':base_epochs if name=='base' else epochs,
               'ema_decay':None if name=='base' else state['ema_decay'],'shared_training_with':arm}
        path=folder/(name+'.pt');torch.save(saved,path)
        entry=dict(arm=name,seed=seed,checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   initial_state_sha256=initial,
                   train_folds=train_folds,evaluation_folds=evaluation_folds,epochs=saved['epochs'],training_seconds=seconds)
        if len(frame):
            evaluated=make_model(name).to(device);evaluated.load_state_dict(weights);evaluated.eval()
            p,elapsed=predict(evaluated,name,loaders['evaluation'],frame,y,device,f'{name} heldout predictions')
            export_predictions(folder/(name+'_predictions.csv'),frame,y,p)
            entry['prediction_seconds']=elapsed
            del evaluated
        entries.append(entry)
    del model,average,optimizer,loaders,state
    gc.collect();torch.cuda.empty_cache()
    return entries
