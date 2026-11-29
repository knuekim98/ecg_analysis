"""QRS-centred context windows; detector scaling never changes model input."""
import numpy as np

DETECTOR_LEADS = ("II", "V2", "V5")
FS_DETECTOR = 500
FS_INPUT = 100
BEFORE = 30
AFTER = 50
WINDOW = BEFORE + AFTER
CONSENSUS_TOLERANCE = 25  # Max cluster span, 50 ms at 500 Hz.


def detect_standardized(signal, fs):
    from wfdb.processing import xqrs_detect

    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("Detector needs a finite one-dimensional signal")
    sd = float(signal.std())
    if sd < 1e-8:
        return np.empty(0, dtype=np.int64)
    return np.asarray(xqrs_detect((signal - signal.mean()) / sd, fs=fs, verbose=False), dtype=np.int64)


def consensus_qrs(per_lead):
    """Accept clusters supported by >=2 of the three leads; no gold labels used."""
    events = sorted((int(t), lead) for lead, peaks in enumerate(per_lead) for t in peaks)
    centres, supports = [], []
    start = 0
    while start < len(events):
        end = start + 1
        while end < len(events) and events[end][0] - events[start][0] <= CONSENSUS_TOLERANCE:
            end += 1
        group = events[start:end]
        leads = {lead for _, lead in group}
        if len(leads) >= 2:
            # XQRS refractory spacing is longer than a cluster, so one event/lead is expected.
            if len(leads) != len(group):
                raise ValueError("Duplicate lead events inside one consensus cluster")
            centres.append(int(np.rint(np.median([t for t, _ in group]))))
            supports.append(len(leads))
        start = end
    return np.asarray(centres, dtype=np.int64), np.asarray(supports, dtype=np.int8)


def complete_mask(qrs500, samples=1000):
    centres = np.rint(np.asarray(qrs500) / 5).astype(np.int64)
    return (centres >= BEFORE) & (centres + AFTER <= samples)


def detect_qrs(signal500):
    """Input [time, II/V2/V5]. Return peaks, source flag and audit candidates."""
    signal500 = np.asarray(signal500)
    if signal500.shape != (5000, 3):
        raise ValueError("Expected a 10-second, 500-Hz II/V2/V5 signal")
    per_lead = [detect_standardized(signal500[:, k], FS_DETECTOR) for k in range(3)]
    consensus, support = consensus_qrs(per_lead)
    if complete_mask(consensus).sum() >= 3:
        selected, source = consensus, "consensus"
    elif complete_mask(per_lead[0]).sum() >= 3:
        selected, source = per_lead[0], "lead_ii_fallback"
    else:
        # Retain available supported windows; do not discard the whole ECG record.
        selected = consensus if len(consensus) else per_lead[0]
        source = "few_or_no_beats"
    return {"qrs500": selected, "source": source, "per_lead": per_lead,
            "consensus": consensus, "support": support}


def extract_windows(signal100, qrs500, scale_mv):
    """Return [N,12,80] beats and [N,5] timing; drop incomplete edge windows.

    Timing columns: previous RR seconds, next RR seconds, time/10,
    previous-RR-present, next-RR-present. Compute RR before edge removal.
    """
    signal = np.asarray(signal100, dtype=np.float32)
    qrs = np.asarray(qrs500, dtype=np.int64)
    if signal.shape != (12, 1000) or not np.isfinite(signal).all():
        raise ValueError("Expected finite [12,1000] model input in mV")
    if (qrs.ndim != 1 or np.any(np.diff(qrs) <= 0)
            or np.any(qrs < 0) or np.any(qrs >= 5000)):
        raise ValueError("QRS positions must be sorted unique 500-Hz sample indices")
    if not np.isfinite(scale_mv) or scale_mv <= 0:
        raise ValueError("Use the positive train-only RMS scale")
    timing = np.zeros((len(qrs), 5), dtype=np.float32)
    timing[:, 2] = qrs / 5000
    timing[1:, 0] = np.diff(qrs) / FS_DETECTOR
    timing[:-1, 1] = np.diff(qrs) / FS_DETECTOR
    timing[1:, 3] = 1
    timing[:-1, 4] = 1
    keep = complete_mask(qrs)
    centres = np.rint(qrs[keep] / 5).astype(np.int64)
    beats = np.empty((len(centres), 12, WINDOW), dtype=np.float32)
    for i, centre in enumerate(centres):
        beats[i] = signal[:, centre - BEFORE:centre + AFTER] / scale_mv
    return {"beats": beats, "timing": timing[keep], "centres100": centres}


def uniform_control(signal100, count, scale_mv):
    """Count-matched uniform windows for the mean-pooling alignment control."""
    if count < 0:
        raise ValueError("Window count cannot be negative")
    centres = (np.array([500]) if count == 1 else
               np.rint(np.linspace(BEFORE, 1000 - AFTER, count)).astype(np.int64))
    if len(np.unique(centres)) != count:
        raise ValueError("Too many windows for unique uniform centres")
    return extract_windows(signal100, centres * 5, scale_mv)


def jitter_windows(signal100, tokens, scale_mv, offsets100):
    """Move training crops only; retain every original token and its QRS timing."""
    offsets = np.asarray(offsets100)
    if (offsets.shape != tokens["centres100"].shape or not np.issubdtype(offsets.dtype, np.integer)
            or np.any(np.abs(offsets) > 4)):
        raise ValueError("Use one integer crop offset per beat in [-4,4] at 100 Hz")
    # Clip rare edge crops rather than deleting beats or padding the waveform.
    centres = np.clip(tokens["centres100"] + offsets, BEFORE, 1000 - AFTER)
    beats = np.empty_like(tokens["beats"])
    for i, centre in enumerate(centres):
        beats[i] = signal100[:, centre - BEFORE:centre + AFTER] / scale_mv
    return {**tokens, "beats": beats}
