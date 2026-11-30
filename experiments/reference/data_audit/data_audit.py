"""Read-only PTB-XL label and signal audit; writes a short Markdown report."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/ptb-xl/1.0.3"
CACHE = ROOT / "data/cache/ptbxl_100hz_f32.npy"
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def equation_errors(x):
    i, ii = x[:, 0], x[:, 1]
    expected = {2: ii - i, 3: -(i + ii) / 2,
                4: i - ii / 2, 5: ii - i / 2}
    return {LEADS[k]: float(np.sqrt(np.mean((x[:, k] - v) ** 2)) /
                            (x[:, k].std() + 1e-8)) for k, v in expected.items()}


def main():
    metadata = pd.read_csv(DATA / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(DATA / "scp_statements.csv", index_col=0)
    mapping = statements.loc[statements.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    eligible = metadata.loc[metadata.strat_fold.le(9)].copy()
    eligible["labels"] = eligible.scp_codes.map(
        lambda s: {mapping[code] for code in ast.literal_eval(s)
                   if code in mapping and mapping[code] in CLASSES}
    )
    train = eligible.loc[eligible.strat_fold.le(8)]
    val = eligible.loc[eligible.strat_fold.eq(9)]
    counts = lambda frame, label: int(frame.labels.map(lambda x: label in x).sum())

    rng = np.random.default_rng(42)
    labeled_train = train.loc[train.labels.map(bool)]
    hyp = labeled_train.loc[labeled_train.labels.map(lambda x: "HYP" in x)]
    other = labeled_train.loc[labeled_train.labels.map(lambda x: "HYP" not in x)]
    ids = np.r_[rng.choice(hyp.index, 64, replace=False),
                rng.choice(other.index, 64, replace=False)]
    cache = np.load(CACHE, mmap_mode="r")
    if cache.shape != (len(metadata), 12, 1000):
        raise ValueError(f"Unexpected packed cache shape: {cache.shape}")

    raw_std, cached_std, raw_error, cached_error = [], [], [], []
    for ecg_id in ids:
        row = metadata.loc[ecg_id]
        raw, _ = wfdb.rdsamp(str(DATA / row.filename_lr))
        packed = np.asarray(cache[metadata.index.get_loc(ecg_id)]).T
        raw_std.append(raw.std(axis=0))
        cached_std.append(packed.std(axis=0))
        raw_error.append(equation_errors(raw))
        cached_error.append(equation_errors(packed))
    raw_std, cached_std = np.asarray(raw_std), np.asarray(cached_std)
    lines = [
        "# 첫 데이터·전처리 감사",
        "",
        "PTB-XL 1.0.3의 fold 1–8과 9만 분석했다. Fold 10 신호와 모델 점수는 사용하지 않았다.",
        "",
        "## 라벨 분포",
        "",
        "| 구분 | train (fold 1–8) | validation (fold 9) |",
        "| --- | ---: | ---: |",
        f"| 전체 기록 | {len(train)} | {len(val)} |",
        f"| 5개 superclass 중 하나 이상 | {int(train.labels.map(bool).sum())} | {int(val.labels.map(bool).sum())} |",
    ]
    lines += [f"| {label} | {counts(train, label)} | {counts(val, label)} |" for label in CLASSES]
    lines += ["", "라벨은 중복 가능하므로 클래스별 양성 수의 합은 기록 수보다 클 수 있다.",
              "", "## 동시 진단 (train)", "", "| 조합 | 기록 수 |", "| --- | ---: |"]
    for a, b in [("MI", "STTC"), ("HYP", "STTC"), ("CD", "HYP"), ("NORM", "MI")]:
        n = int(train.labels.map(lambda x: a in x and b in x).sum())
        lines.append(f"| {a} + {b} | {n} |")
    lines += [
        "", "## 원 신호와 기존 캐시", "",
        "Train의 HYP 양성 64건과 HYP 음성 64건을 seed 42로 추출했다. 원 신호와 같은 기록의 기존 캐시를 비교했다.",
        "유도별 표준편차는 전압 크기의 간단한 대리 지표이며, 임상 전압 기준이나 인과 효과는 아니다.",
        "", "| 유도 | 원 신호 SD: HYP+ 중앙값 | 원 신호 SD: HYP− 중앙값 | 캐시 SD: HYP+ / HYP− 중앙값 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for lead in ["I", "II", "V1", "V5", "V6"]:
        k = LEADS.index(lead)
        lines.append(f"| {lead} | {np.median(raw_std[:64, k]):.4f} | "
                     f"{np.median(raw_std[64:, k]):.4f} | "
                     f"{np.median(cached_std[:64, k]):.3f} / {np.median(cached_std[64:, k]):.3f} |")
    lines += ["", "## Limb lead 선형식 잔차", "",
              "각 잔차 RMS를 해당 유도의 기록별 SD로 나눈 뒤, 128건의 중앙값을 제시한다. 작을수록 식을 잘 만족한다.",
              "", "| 계산 유도 | 원 신호 | 기존 정규화 캐시 |", "| --- | ---: | ---: |"]
    for lead in ["III", "aVR", "aVL", "aVF"]:
        lines.append(f"| {lead} | {np.median([e[lead] for e in raw_error]):.4f} | "
                     f"{np.median([e[lead] for e in cached_error]):.4f} |")
    lines += ["", "기존 캐시는 기록마다 각 유도의 평균을 빼고 SD로 나눈다. 따라서 절대 전압 크기와 원 신호의 유도 간 선형식을 입력 표현에서 보존하지 않는다.",
              "다음 단계는 같은 5-label 체크포인트의 validation 클래스별 오류 분석이다.", ""]
    output = ROOT / "experiments/reference/data_audit/RESULTS.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
