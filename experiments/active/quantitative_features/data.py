"""Five waveform features scaled only on the selected training folds."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ecg.beat.cache import ROOT, PEAK_FILE
from ecg.beat.preprocessing import BeatDataset, build_dataloaders, collate_records
from experiments.reference.quality_morphology import features as measures

FEATURES = ('median_rr_ms', 'rr_cv', 'beat_residual_ratio', 'chest_qrs_ptp_mv', 'baseline_power_ratio')
PROTOCOLS = {8:'quantitative_features_internal8_v1', 9:'quantitative_features_confirmation9_v1'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(json.dumps(list(map(int, ids)), separators=(',', ':')).encode()).hexdigest()


def fit_scaler(values):
    if not np.isfinite(values).any(axis=0).all():
        raise ValueError('Feature entirely missing in training subset')
    values = np.where(np.isfinite(values), values, np.nan)
    median = np.nanmedian(values, axis=0)
    iqr = np.nanquantile(values, .75, axis=0) - np.nanquantile(values, .25, axis=0)
    return dict(median=median.tolist(), iqr=np.where(iqr > 1e-12, iqr, 1.).tolist(), clip=5.)


def transform(values, scaler):
    missing = ~np.isfinite(values)
    median, iqr = np.asarray(scaler['median']), np.asarray(scaler['iqr'])
    scaled = (np.where(missing, median, values) - median) / iqr
    return np.concatenate([np.clip(scaled, -scaler['clip'], scaler['clip']), missing], axis=1).astype(np.float32)


def feature_table(loaders, data_dir, cache_dir, validation_fold=8):
    datasets = [loaders[key].dataset for key in ('train', 'val')]
    ids = np.concatenate([base.frame.index.to_numpy() for base in datasets])
    source = dict(protocol=PROTOCOLS[validation_fold], ids_sha256=ids_sha(ids), features=list(FEATURES),
        waveform_code_sha256=hashlib.sha256(Path(measures.__file__).read_text().encode()).hexdigest(),
        qrs_sha256=sha(cache_dir/PEAK_FILE),
        raw_manifest_sha256=sha(cache_dir/'ptbxl_100hz_raw_mv_v1.json'),
        metadata_sha256=sha(data_dir/'ptbxl_database.csv'))
    path = cache_dir/f'ptbxl_quant_folds1to{validation_fold}_v1.csv'
    manifest_path = path.with_suffix('.json')
    cached = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if path.exists() and cached.get('inputs') == source:
        if sha(path) != cached['table_sha256']:
            raise ValueError('Quantitative cache checksum differs')
        table = pd.read_csv(path, float_precision='round_trip').set_index('ecg_id')
    else:
        rows = []
        signals = np.load(datasets[0].signal_path, mmap_mode='r')
        with tqdm(total=len(ids), desc=f'Quantitative features: folds 1-{validation_fold}', mininterval=1) as progress:
            for base in datasets:
                for ecg_id, index in zip(base.frame.index, base.signal_indices):
                    values = measures.waveform_features(signals[index], base.records[str(ecg_id)]['qrs500'])
                    rows.append(dict(ecg_id=int(ecg_id), **{key:values[key] for key in FEATURES}))
                    progress.update(1)
        table = pd.DataFrame(rows).set_index('ecg_id')
        table.to_csv(path, lineterminator='\n')
        manifest_path.write_text(json.dumps(dict(inputs=source, table_sha256=sha(path)), indent=2))
    if not table.index.is_unique or table.index.tolist() != ids.tolist() or table.columns.tolist() != list(FEATURES):
        raise ValueError('Quantitative cache cohort or feature order differs')
    return table, source


class QuantDataset(BeatDataset):
    def __init__(self, base, quantitative, settings):
        super().__init__(base.frame, base.labels, base.signal_indices, base.signal_path,
                         base.records, base.normalization, paired=base.paired)
        self.quantitative = quantitative
        self.settings = settings

    def __getitem__(self, index):
        return {**super().__getitem__(index), 'quantitative':torch.from_numpy(self.quantitative[index])}


def collate_quant(records):
    return {**collate_records(records), 'quantitative':torch.stack([row['quantitative'] for row in records])}


def build_feature_loaders(data_dir=ROOT/'data/ptb-xl/1.0.3', cache_dir=ROOT/'data/cache',
                          local_cache_dir=None, batch_size=128, seed=42, num_workers=0,
                          uniform=False, normalization=None, train_jitter=0, paired_train=False,
                          feature_settings=None, validation_fold=8):
    if validation_fold not in PROTOCOLS:
        raise ValueError('Only internal fold 8 or confirmation fold 9 are allowed')
    if uniform or train_jitter:
        raise ValueError('Quantitative study uses paired record crops only')
    if normalization is not None and normalization.get('fit_split') != f'labeled_train_folds_1_to_{validation_fold-1}':
        raise ValueError(f'Fold {validation_fold} requires normalization fitted on folds 1-{validation_fold-1}')
    loaders, classes, manifest = build_dataloaders(data_dir, cache_dir, local_cache_dir, batch_size,
        seed, num_workers, normalization=normalization, paired_train=paired_train, validation_fold=validation_fold)
    table, source = feature_table(loaders, Path(data_dir), Path(cache_dir), validation_fold)
    train, val = (loaders[key].dataset.frame for key in ('train', 'val'))
    scaler = feature_settings['scaler'] if feature_settings is not None else fit_scaler(table.loc[train.index].to_numpy())
    settings = dict(protocol=PROTOCOLS[validation_fold], train_folds=list(range(1,validation_fold)), validation_fold=validation_fold,
        features=list(FEATURES), missing_flags=True, scaler=scaler, source=source,
        train_records=len(train), validation_records=len(val),
        train_patients=int(train.patient_id.nunique()), validation_patients=int(val.patient_id.nunique()),
        train_ids_sha256=ids_sha(train.index), validation_ids_sha256=ids_sha(val.index),
        extraction='raw_mV_original_QRS_windows_fixed_across_crops', head='10_to_16_GELU_to_5_zero_final')
    if feature_settings is not None and settings != feature_settings:
        raise ValueError('Feature input provenance or internal split differs from checkpoint')
    for key in ('train', 'val'):
        previous = loaders[key]
        values = transform(table.loc[previous.dataset.frame.index].to_numpy(), scaler)
        dataset = QuantDataset(previous.dataset, values, settings)
        loaders[key] = DataLoader(dataset, batch_size=batch_size, shuffle=key=='train',
            generator=previous.generator, num_workers=num_workers, persistent_workers=num_workers>0,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_quant)
    return loaders, classes, manifest
