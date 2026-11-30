"""Compare existing CD scores and plot observed context; no fitting or new predictions."""
import ast
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ecg.baseline.cache_utils import load_signal_cache
from ecg.beat.cache import read_metadata


def main():
    output = ROOT / "outputs/reference/context_windows"
    meta = pd.read_csv(ROOT / "data/ptb-xl/1.0.3/ptbxl_database.csv", index_col="ecg_id")
    runs = [("a", "reference/beat_models", name) for name in ("global-cnn", "beat-mean-jitter", "beat-class-attention-jitter")]
    runs += [("b", "archive/lead_geometry/stage4_contrast", "beat-contrast-" + mode + "-jitter") for mode in ("neighbor", "scrambled")]
    frames = {name: pd.read_csv(ROOT / "checkpoints" / folder / f"{family}_{name}_qrs-v1_seed42_validation/validation_predictions.csv").set_index("ecg_id")
              for family, folder, name in runs}
    reference = frames["beat-class-attention-jitter"]
    assert meta.loc[reference.index].strat_fold.eq(9).all()
    for frame in frames.values():
        pd.testing.assert_frame_equal(frame.filter(like="true_"), reference.filter(like="true_"))
    codes = meta.loc[reference.index, "scp_codes"].map(ast.literal_eval)
    rows = []
    for code in ("1AVB", "IVCD", "LAFB", "IRBBB", "CRBBB", "CLBBB"):
        positive = codes.map(lambda row: row.get(code, 0) > 0).to_numpy() & reference.true_CD.eq(1).to_numpy()
        negative = reference.true_CD.eq(0).to_numpy()
        keep = positive | negative
        row = {"code": code, "positive": int(positive.sum()), "negative": int(negative.sum())}
        for name, frame in frames.items():
            row[name] = roc_auc_score(positive[keep], frame.p_CD.to_numpy()[keep])
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "model_cd_cohorts.csv", index=False)
    records = pd.read_csv(output / "records.csv").set_index("ecg_id")
    beats = pd.read_csv(output / "beats.csv").query("policy == 'current'")
    assert records.index.equals(reference.index)
    statements = pd.read_csv(ROOT / "data/ptb-xl/1.0.3/scp_statements.csv", index_col=0)
    diagnostic = statements[statements.diagnostic.eq(1)]
    cd_codes = set(diagnostic.index[diagnostic.diagnostic_class.eq("CD")])
    records["cd_code_count"] = codes.map(lambda row: sum(code in cd_codes for code in row))
    coverage_errors, cooccurrence = [], []
    for mode in ("same", "union"):
        col = "p_" + mode + "_full"
        frame = beats[["ecg_id", col]].copy()
        frame[col] = frame[col].astype(float)
        records[mode] = frame.groupby("ecg_id")[col].mean()
    for code in ("1AVB", "IVCD"):
        for isolated in (False, True):
            code_group = records.cd_code_count.eq(1) if isolated else records.cd_code_count.gt(1)
            frame = records[records["code_" + code] & code_group]
            cooccurrence.append({"code": code, "isolated_within_CD": isolated, "records": len(frame),
                "median_p_CD": frame.p_CD.median(), "mean_CD_BCE": -np.log(frame.p_CD.clip(1e-7, 1 - 1e-7)).mean()})
            subset = records[records["code_" + code] & (records.cd_code_count.eq(1) if isolated else True)]
            for mode in ("same", "union"):
                for inside in (True, False):
                    frame = subset[subset[mode].eq(1) if inside else subset[mode].lt(1)]
                    coverage_errors.append({"cohort": code + ("_only_CD" if isolated else ""), "mode": mode,
                        "all_available_P_inside": inside, "records": len(frame), "median_p_CD": frame.p_CD.median(),
                        "mean_CD_BCE": -np.log(frame.p_CD.clip(1e-7, 1 - 1e-7)).mean()})
    pd.DataFrame(coverage_errors).to_csv(output / "coverage_error_groups.csv", index=False)
    pd.DataFrame(cooccurrence).to_csv(output / "cooccurrence_errors.csv", index=False)
    _, labeled, _ = read_metadata(ROOT / "data/ptb-xl/1.0.3")
    mapping = diagnostic.diagnostic_subclass.to_dict()
    label_sets = labeled.scp_codes.map(lambda value: {mapping[code] for code in ast.literal_eval(value) if code in mapping})
    label_rows = []
    for subclass, group in diagnostic.groupby("diagnostic_subclass"):
        positive = label_sets.map(lambda values: subclass in values)
        label_rows.append({"subclass": subclass, "superclass": group.diagnostic_class.iloc[0],
            "train_positive": int((positive & labeled.strat_fold.le(8)).sum()),
            "validation_positive": int((positive & labeled.strat_fold.eq(9)).sum())})
    pd.DataFrame(label_rows).to_csv(output / "subclass_counts.csv", index=False)
    features = beats.copy()
    features["pr_ms"] = features.qrs_on_ms - features.p_on_ms
    features["qrs_duration_ms"] = features.qrs_off_ms - features.qrs_on_ms
    features.groupby("ecg_id")[["pr_ms", "qrs_duration_ms", "p_on_ms", "t_off_ms"]].median().to_csv(output / "record_intervals.csv")
    candidates = beats[beats.p_on_ms.notna() & beats.match_error_ms.le(20)].ecg_id.unique()
    choices, selected = [], set()
    for code, ascending in [("1AVB", True), ("IVCD", True), ("1AVB", False), ("IVCD", False)]:
        frame = records.loc[records.index.isin(candidates) & records["code_" + code] & ~records.index.isin(selected)]
        if not frame.empty:
            ecg_id = int(frame.p_CD.sort_values(ascending=ascending).index[0])
            selected.add(ecg_id)
            choices.append((ecg_id, code, "low" if ascending else "high"))
    raw = load_signal_cache(meta, 100, ROOT / "data/cache")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    example_rows = []
    for ax, (ecg_id, code, score_group) in zip(axes.flat, choices):
        frame = beats[beats.ecg_id.eq(ecg_id) & beats.p_on_ms.notna() & beats.match_error_ms.le(20)]
        # Show the earliest available P onset relative to its own window, not an unobserved waveform.
        beat = frame.sort_values("p_on_ms").iloc[0]
        centre = beat.centre500 / 5
        time = (np.arange(1000) - centre) * 10
        keep = (time >= -700) & (time <= 800)
        signal = raw[meta.index.get_loc(ecg_id), 1]
        ax.axvspan(-300, 500, color="grey", alpha=.16, label="Current token")
        ax.plot(time[keep], signal[keep], lw=1, color="#1e4f85", label="Lead II (100 Hz)")
        ax.axvline(0, color="black", lw=.8, label="XQRS rounded centre")
        for wave, color in [("p", "#5b9bd5"), ("qrs", "#777777"), ("t", "#e49b31")]:
            left, right = beat.get(wave + "_on_ms"), beat.get(wave + "_off_ms")
            if pd.notna(left) and pd.notna(right):
                ax.axvspan(left, right, alpha=.25, color=color, label=wave.upper() + " automatic global marks")
        ax.set_title(f"{code}, {score_group} A CD score: ECG {ecg_id}, p(CD)={records.loc[ecg_id, 'p_CD']:.3f}")
        ax.set(xlabel="Time relative to token centre (ms)", ylabel="mV", xlim=(-700, 800))
        ax.grid(alpha=.15)
        example_rows.append({"ecg_id": ecg_id, "code": code, "selection": score_group + " CD score",
                             "p_CD": records.loc[ecg_id, "p_CD"], **beat.to_dict()})
    for ax in list(axes.flat)[len(choices):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Selected examples, not representative estimates; ECGDeli marks are automatic and global")
    fig.tight_layout()
    fig.savefig(output / "context_examples.png", dpi=165)
    plt.close(fig)
    pd.DataFrame(example_rows).to_csv(output / "examples.csv", index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
