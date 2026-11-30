"""Descriptive waveform measures; never transforms the classifier input cache."""
import numpy as np
from ecg.beat.tokenization import extract_windows

WAVE_FEATURES = ('baseline_power_ratio','beat_residual_ratio','chest_qrs_ptp_mv','median_rr_ms','rr_cv')
PRIMARY = ('artifact_flag', *WAVE_FEATURES, 'qrs_duration_ms', 'pr_ms')
ARTIFACTS = ('baseline_drift','static_noise','burst_noise','electrodes_problems')


def beat_residuals(beats):
    beats=np.asarray(beats,dtype=np.float64)
    if len(beats)<3:return np.full(len(beats),np.nan)
    corrected=beats-beats[:,:,:10].mean(axis=2,keepdims=True)
    template=np.median(corrected,axis=0)
    energy=np.mean(template**2)
    return np.mean((corrected-template)**2,axis=(1,2))/energy if energy>1e-12 else np.full(len(beats),np.nan)


def waveform_features(signal, qrs500):
    signal=np.asarray(signal,dtype=np.float64)
    if signal.shape!=(12,1000) or not np.isfinite(signal).all():
        raise ValueError('Expected finite 12-lead, 100-Hz raw mV signal')
    beats=extract_windows(signal,qrs500,1.)['beats'].astype(np.float64)
    rr=np.diff(np.asarray(qrs500,dtype=float))*2
    centred=signal-signal.mean(axis=1,keepdims=True)
    power=np.square(np.abs(np.fft.rfft(centred,axis=1))).sum(axis=0)
    frequencies=np.fft.rfftfreq(1000,1/100)
    energy=power[(frequencies>=.1)&(frequencies<=45)].sum()
    result=dict(raw_rms_mv=float(np.sqrt(np.mean(signal**2))),n_complete=len(beats),
        baseline_power_ratio=float(power[(frequencies>=.1)&(frequencies<=.5)].sum()/energy) if energy>0 else np.nan,
        median_rr_ms=float(np.median(rr)) if len(rr) else np.nan,
        rr_cv=float(rr.std()/rr.mean()) if len(rr)>=3 and rr.mean()>0 else np.nan,
        chest_qrs_ptp_mv=np.nan,beat_residual_ratio=np.nan)
    if len(beats):
        result['chest_qrs_ptp_mv']=float(np.median(np.ptp(beats[:,6:,20:41],axis=2).max(axis=1)))
    if len(beats)>=3:
        result['beat_residual_ratio']=float(np.median(beat_residuals(beats)))
    return result


def assign_bins(values, cutoffs):
    values=np.asarray(values,dtype=float)
    return np.where(~np.isfinite(values),'unknown',
                    np.where(values<cutoffs[0],'low',np.where(values<cutoffs[1],'middle','high')))
