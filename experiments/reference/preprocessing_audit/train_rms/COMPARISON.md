# Preprocessing comparison: validation fold 9



| model | preprocessing | macro_auroc | macro_auprc_ap | fmax |

| --- | --- | --- | --- | --- |

| cnn | record-zscore | 0.9009 | 0.7495 | 0.7781 |

| transformer | record-zscore | 0.8931 | 0.7360 | 0.7768 |

| cnn | train-rms-v1 | 0.9177 | 0.7902 | 0.7897 |

| transformer | train-rms-v1 | 0.9168 | 0.7959 | 0.7902 |



## Paired deltas (new minus old)



| model | metric | record_zscore | train_rms | delta | delta_ci95_low | delta_ci95_high |

| --- | --- | --- | --- | --- | --- | --- |

| cnn | macro_auroc | 0.9009 | 0.9177 | 0.0168 | 0.0116 | 0.0224 |

| cnn | HYP_auroc | 0.8195 | 0.8937 | 0.0743 | 0.0533 | 0.0939 |

| cnn | HYP_auroc_STTC0 | 0.7595 | 0.8595 | 0.1000 | 0.0667 | 0.1338 |

| transformer | macro_auroc | 0.8931 | 0.9168 | 0.0237 | 0.0182 | 0.0300 |

| transformer | HYP_auroc | 0.8001 | 0.8953 | 0.0951 | 0.0759 | 0.1186 |

| transformer | HYP_auroc_STTC0 | 0.7354 | 0.8594 | 0.1240 | 0.0913 | 0.1601 |



500 paired patient bootstrap samples, seed 42. These confidence intervals do not include training-seed variability.



## Per-class ranking



| model | class | auroc_old | auroc_new | auroc_delta | auprc_ap_old | auprc_ap_new |

| --- | --- | --- | --- | --- | --- | --- |

| cnn | CD | 0.9203 | 0.9182 | -0.0021 | 0.8184 | 0.8373 |

| cnn | HYP | 0.8195 | 0.8937 | 0.0743 | 0.4646 | 0.6222 |

| cnn | MI | 0.9123 | 0.9120 | -0.0004 | 0.7947 | 0.8002 |

| cnn | NORM | 0.9317 | 0.9363 | 0.0047 | 0.9021 | 0.9161 |

| cnn | STTC | 0.9206 | 0.9282 | 0.0076 | 0.7678 | 0.7753 |

| transformer | CD | 0.9101 | 0.9162 | 0.0060 | 0.8116 | 0.8363 |

| transformer | HYP | 0.8001 | 0.8953 | 0.0951 | 0.4185 | 0.6452 |

| transformer | MI | 0.9048 | 0.9097 | 0.0049 | 0.7818 | 0.8019 |

| transformer | NORM | 0.9292 | 0.9365 | 0.0074 | 0.8999 | 0.9144 |

| transformer | STTC | 0.9212 | 0.9262 | 0.0050 | 0.7682 | 0.7816 |



Both checkpoint pairs use seed 42. Historical checkpoints do not record all training settings; comparisons use the archived Colab settings as context.



Fmax is optimized on validation, so it is descriptive rather than a held-out threshold performance estimate.



![AUROC change](../../../../outputs/reference/baselines/train_rms/preprocessing_delta.png)
