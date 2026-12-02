"""Metadata and compact, versioned QRS cache shared by preparation and training."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .tokenization import BEFORE, AFTER, complete_mask

ROOT = Path(__file__).resolve().parents[2]
from ecg.baseline.cache_utils import cache_manifest

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
PEAK_FILE = "ptbxl_qrs500_consensus_v1.json"


def read_metadata(data_dir, *, folds=range(1, 10)):
    metadata = pd.read_csv(Path(data_dir) / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(Path(data_dir) / "scp_statements.csv", index_col=0)
    mapping = statements.loc[statements.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    frame = metadata.loc[metadata.strat_fold.isin(folds)]
    labels = np.asarray([[float(c in {mapping.get(code) for code in ast.literal_eval(s)})
                          for c in CLASSES] for s in frame.scp_codes], dtype=np.float32)
    keep = labels.sum(axis=1) > 0
    return metadata, frame.loc[keep].copy(), labels[keep]


def peak_manifest(metadata, frame):
    records = [(str(i), str(v)) for i, v in frame.filename_hr.items()]
    signature = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "qrs500_consensus_v1", "detector": "wfdb_xqrs_default",
            "detector_fs": 500, "detector_leads": ["II", "V2", "V5"],
            "detector_normalization": "record_lead_zscore", "consensus_span_samples": 25,
            "minimum_complete_for_consensus": 3, "fallback": "lead_ii",
            "input_fs": 100, "before_samples": BEFORE, "after_samples": AFTER,
            "records_sha256": signature,
            "raw_record_order_sha256": cache_manifest(metadata, 100)["record_order_sha256"]}


def load_peak_cache(path, metadata, frame):
    cache = json.loads(Path(path).read_text(encoding="utf-8"))
    if cache["manifest"] != peak_manifest(metadata, frame):
        raise ValueError("QRS cache configuration or records differ; regenerate locally")
    if set(cache["records"]) != set(frame.index.astype(str)):
        raise ValueError("QRS cache is incomplete or contains unexpected records")
    for ecg_id, record in cache["records"].items():
        qrs = np.asarray(record["qrs500"])
        support = np.asarray(record["support"])
        if (qrs.ndim != 1 or (qrs.size and not np.issubdtype(qrs.dtype, np.integer))
                or np.any(np.diff(qrs) <= 0) or np.any(qrs < 0) or np.any(qrs >= 5000)
                or len(record["support"]) != len(qrs)
                or np.any(support < 1) or np.any(support > 3)
                or record["n_complete"] != int(complete_mask(qrs).sum())
                or record["source"] not in {"consensus", "lead_ii_fallback", "few_or_no_beats", "detector_error"}):
            raise ValueError(f"Invalid QRS record: {ecg_id}")
    return cache
