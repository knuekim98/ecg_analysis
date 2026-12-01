"""Audit real 500-Hz information before a matched 250-Hz bandwidth experiment."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, welch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, read_metadata
from ecg.baseline.cache_utils import LEADS, load_signal_cache


def resolution_views(signal500):
    x = np.asarray(signal500, dtype=np.float32)
    if x.shape != (12,5000) or not np.isfinite(x).all():
        raise ValueError('Expected finite [12,5000] physical mV signal')
    high = resample_poly(x,1,2,axis=-1,window=('kaiser',5.),padtype='line')
    low100 = resample_poly(x,1,5,axis=-1,window=('kaiser',5.),padtype='line')
    low = resample_poly(low100,5,2,axis=-1,window=('kaiser',5.),padtype='line')
    return high.astype(np.float32), low.astype(np.float32), low100.astype(np.float32)


def read_physical(path):
    import wfdb
    x, fields = wfdb.rdsamp(str(path))
    if ([s.upper() for s in fields['sig_name']] != LEADS or fields['fs'] != 500
            or any(u != 'mV' for u in fields['units'])):
        raise ValueError(f'Unexpected waveform metadata: {path}')
    return x.T.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/active/input_resolution/audit')
    args=parser.parse_args()
    metadata,frame,labels=read_metadata(args.data_dir)
    signals=load_signal_cache(metadata,100,args.cache_dir)
    rng=np.random.default_rng(42)
    # Fixed uniform sampling within each development fold; no test or fold9 waveform reads.
    ids=np.concatenate([rng.choice(frame.index[frame.strat_fold.eq(f)],32,replace=False) for f in range(1,9)])
    rows=[]; representative=None
    for ecg_id in tqdm(ids,desc='Auditing 500-Hz originals',mininterval=1):
        x=read_physical(args.data_dir/metadata.loc[ecg_id,'filename_hr'])
        high,low,down=resolution_views(x)
        official=np.asarray(signals[metadata.index.get_loc(ecg_id)],dtype=np.float64)
        # Ignore file/filter boundaries when comparing phase and physical scale.
        a,b=official[:,20:-20],down[:,20:-20].astype(np.float64)
        rms=np.sqrt(np.mean(a*a));gain=float(np.sum(a*b)/max(np.sum(b*b),1e-20))
        lags=range(-2,3)
        correlations=[np.corrcoef(a[:,2:-2].ravel(),b[:,2+j:b.shape[1]-2+j].ravel())[0,1] for j in lags]
        f,p=welch(x,fs=500,nperseg=1000,axis=-1)
        power=p.sum(axis=0);total=power[(f>=.5)&(f<=125)].sum()
        residual=np.sqrt(np.mean((high[:,50:-50]-low[:,50:-50])**2))
        row=dict(ecg_id=int(ecg_id),fold=int(frame.loc[ecg_id,'strat_fold']),
            official100_vs_resampled_correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]),
            relative_rmse=float(np.sqrt(np.mean((a-b)**2))/max(rms,1e-12)),gain=gain,
            best_lag_ms=int(list(lags)[int(np.argmax(correlations))]*10),
            power50to100_fraction=float(power[(f>=50)&(f<100)].sum()/max(total,1e-20)),
            power100to125_fraction=float(power[(f>=100)&(f<=125)].sum()/max(total,1e-20)),
            added_band_rms_mv=float(residual),
            added_band_relative_rms=float(residual/max(np.sqrt(np.mean(high[:,50:-50]**2)),1e-12)))
        rows.append(row)
        if representative is None: representative=(int(ecg_id),high,low,f,p)
    table=pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    table.to_csv(args.output_dir/'sample_records.csv',index=False)
    quantiles=table.drop(columns=['ecg_id','fold','best_lag_ms']).quantile([.05,.5,.95]).to_dict()
    summary=dict(sample_records=len(table),sampling='32 uniformly sampled records per fold1-8; seed42',
        waveform_folds=sorted(table.fold.unique().astype(int).tolist()),
        lag_counts={str(k):int(v) for k,v in table.best_lag_ms.value_counts().items()},quantiles=quantiles,
        units='mV',transform='scipy resample_poly Kaiser5 line padding; high500->250; low500->100->250',
        interpretation='Extra bandwidth can include both diagnostic waveform and noise; no performance claim.')
    (args.output_dir/'audit.json').write_text(json.dumps(summary,indent=2))
    ecg_id,high,low,f,p=representative
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    time=np.arange(2500)/250
    axes[0].plot(time,high[1],label='500 -> 250 Hz');axes[0].plot(time,low[1],label='500 -> 100 -> 250 Hz',alpha=.8)
    axes[0].set(xlim=(2,3),xlabel='Seconds',ylabel='Lead II (mV)',title=f'Preselected example {ecg_id}')
    axes[0].legend(fontsize=8)
    axes[1].semilogy(f,p.mean(axis=0));axes[1].axvline(50,color='black',ls='--')
    axes[1].set(xlim=(0,125),xlabel='Hz',ylabel='Mean PSD',title='Example power spectrum')
    axes[2].hist(table.added_band_relative_rms,bins=25)
    axes[2].set(xlabel='Added-band RMS / 250-Hz RMS',ylabel='Records',title='Development sample (n=256)')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.output_dir/'audit.png',dpi=170);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
