"""Two-pass SAM with exact parameter restoration and two persistent BN updates."""
import torch
from ecg.beat.consistency import paired_loss
from ecg.beat.evaluate import move_batch


def sam_step(model,batch,criterion,weight,optimizer,rho):
    optimizer.zero_grad(set_to_none=True)
    loss,bce,js=paired_loss(model,batch,criterion,weight)
    if not torch.isfinite(loss):raise ValueError('Non-finite first SAM loss')
    loss.backward()
    params=[p for p in model.parameters() if p.grad is not None]
    norm=torch.stack([p.grad.norm(2) for p in params]).norm(2)
    if not torch.isfinite(norm):raise ValueError('Non-finite SAM gradient')
    original=[p.detach().clone() for p in params]
    # Restore all buffers, including BN counters; second-pass batch stats remain active.
    buffers=[(b,b.detach().clone()) for b in model.buffers()]
    with torch.no_grad():
        for p in params:p.add_(p.grad*(rho/(norm+1e-12)))
    try:
        optimizer.zero_grad(set_to_none=True)
        second,_,_=paired_loss(model,batch,criterion,weight)
        if not torch.isfinite(second):raise ValueError('Non-finite perturbed SAM loss')
        second.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('Non-finite perturbed SAM gradient')
    finally:
        with torch.no_grad():
            for p,value in zip(params,original):p.copy_(value)
            for buffer,value in buffers:buffer.copy_(value)
    optimizer.step()
    return tuple(float(x.detach()) for x in (loss,bce,js,second,rho*norm/(norm+1e-12)))


def epoch_loss(model,loader,device,criterion,optimizer,progress=None,postfix=None,
               metric_name='train',consistency_weight=1.,components=None):
    model.train();sums=[0.]*5;count=0
    if postfix is None:postfix={}
    for batch in loader:
        batch=move_batch(batch,device)
        values=sam_step(model,batch,criterion,consistency_weight,optimizer,model.rho)
        n=len(batch['labels']);count+=n
        sums=[total+n*value for total,value in zip(sums,values)]
        if progress is not None:
            postfix.update(train=f'{sums[0]/count:.4f}',perturbed=f'{sums[3]/count:.4f}')
            progress.set_postfix(postfix,refresh=False);progress.update(1)
    if components is not None:
        components.update(train_bce=sums[1]/count,train_js=sums[2]/count,
                          train_perturbed_loss=sums[3]/count,train_perturbation_norm=sums[4]/count)
    return sums[0]/count
