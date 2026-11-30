# Frozen baseline error analysis: validation fold 9



Records: 2146; patients: 1917. No fold 10 inference or retraining.



## Aggregate scores



| model | macro_auroc | macro_auprc_ap | fmax | fmax_threshold | micro_f1_at_0.5 |

| --- | --- | --- | --- | --- | --- |

| cnn | 0.9009 | 0.7495 | 0.7781 | 0.2844 | 0.7320 |

| transformer | 0.8931 | 0.7360 | 0.7768 | 0.3418 | 0.7299 |



Fmax is optimized on these same validation labels; it is descriptive, not an independent estimate of a deployed threshold. All error counts below use 0.5 without tuning.



## Per-class scores and errors



| model | class | positive | auroc | auprc_ap | fp | fn | precision | recall |

| --- | --- | --- | --- | --- | --- | --- | --- | --- |

| cnn | CD | 495 | 0.9203 | 0.8184 | 87 | 148 | 0.7995 | 0.7010 |

| cnn | HYP | 268 | 0.8195 | 0.4646 | 10 | 232 | 0.7826 | 0.1343 |

| cnn | MI | 540 | 0.9123 | 0.7947 | 158 | 157 | 0.7079 | 0.7093 |

| cnn | NORM | 955 | 0.9317 | 0.9021 | 162 | 150 | 0.8325 | 0.8429 |

| cnn | STTC | 528 | 0.9206 | 0.7678 | 95 | 195 | 0.7780 | 0.6307 |

| transformer | CD | 495 | 0.9101 | 0.8116 | 68 | 190 | 0.8177 | 0.6162 |

| transformer | HYP | 268 | 0.8001 | 0.4185 | 37 | 212 | 0.6022 | 0.2090 |

| transformer | MI | 540 | 0.9048 | 0.7818 | 70 | 240 | 0.8108 | 0.5556 |

| transformer | NORM | 955 | 0.9292 | 0.8999 | 200 | 107 | 0.8092 | 0.8880 |

| transformer | STTC | 528 | 0.9212 | 0.7682 | 131 | 145 | 0.7451 | 0.7254 |



## Paired patient bootstrap



95% percentile intervals, seed 42, 500 paired resamples:



- cnn: [0.8928, 0.9091]

- transformer: [0.8840, 0.9018]

- transformer_minus_cnn: [-0.0125, -0.0030]



These intervals reflect validation patient sampling, not variability across training seeds.



## Shared and model-specific errors



| class | both_wrong | cnn_only_wrong | transformer_only_wrong | both_correct |

| --- | --- | --- | --- | --- |

| CD | 187 | 48 | 71 | 1840 |

| HYP | 213 | 29 | 36 | 1868 |

| MI | 204 | 111 | 106 | 1725 |

| NORM | 228 | 84 | 79 | 1755 |

| STTC | 210 | 80 | 66 | 1790 |



## Subgroups



| group | model | n | label_error_rate | any_label_error_rate | positive_class_recall |

| --- | --- | --- | --- | --- | --- |

| single_label | cnn | 1637 | 0.1037 | 0.3476 | — |

| single_label | transformer | 1637 | 0.0970 | 0.2932 | — |

| multiple_labels | cnn | 509 | 0.2141 | 0.7407 | — |

| multiple_labels | transformer | 509 | 0.2381 | 0.7898 | — |

| noise_annotated | cnn | 528 | 0.1341 | 0.4564 | — |

| noise_annotated | transformer | 528 | 0.1390 | 0.4337 | — |

| no_noise_annotation | cnn | 1618 | 0.1286 | 0.4357 | — |

| no_noise_annotation | transformer | 1618 | 0.1277 | 0.4036 | — |

| extra_beats_annotated | cnn | 187 | 0.1668 | 0.6096 | — |

| extra_beats_annotated | transformer | 187 | 0.1604 | 0.5561 | — |

| pacemaker_annotated | cnn | 2 | 0.3000 | 1.0000 | — |

| pacemaker_annotated | transformer | 2 | 0.3000 | 1.0000 | — |

| baseline_drift | cnn | 226 | 0.1381 | 0.4469 | — |

| baseline_drift | transformer | 226 | 0.1460 | 0.4425 | — |

| static_noise | cnn | 321 | 0.1296 | 0.4579 | — |

| static_noise | transformer | 321 | 0.1315 | 0.4174 | — |

| burst_noise | cnn | 47 | 0.1319 | 0.4468 | — |

| burst_noise | transformer | 47 | 0.1489 | 0.4468 | — |

| electrodes_problems | cnn | 4 | 0.2000 | 0.7500 | — |

| electrodes_problems | transformer | 4 | 0.3000 | 0.7500 | — |

| HYP+_STTC- | cnn | 136 | — | — | 0.0294 |

| HYP+_STTC+ | cnn | 132 | — | — | 0.2424 |

| STTC+_HYP- | cnn | 396 | — | — | 0.5732 |

| STTC+_HYP+ | cnn | 132 | — | — | 0.8030 |

| MI+_STTC- | cnn | 395 | — | — | 0.6684 |

| MI+_STTC+ | cnn | 145 | — | — | 0.8207 |

| HYP+_STTC- | transformer | 136 | — | — | 0.0441 |

| HYP+_STTC+ | transformer | 132 | — | — | 0.3788 |

| STTC+_HYP- | transformer | 396 | — | — | 0.6894 |

| STTC+_HYP+ | transformer | 132 | — | — | 0.8333 |

| MI+_STTC- | transformer | 395 | — | — | 0.5291 |

| MI+_STTC+ | transformer | 145 | — | — | 0.6276 |



Subgroups overlap. No quality annotation means no recorded annotation, not proven clean signals. Differences may reflect diagnosis mix, prevalence and group size, rather than a causal quality effect.



## Exploratory HYP ranking within STTC strata



| STTC_label | model | n | HYP_positive | prevalence | auroc | auprc_ap | recall_at_0.5 |

| --- | --- | --- | --- | --- | --- | --- | --- |

| 0 | cnn | 1618 | 136 | 0.0841 | 0.7595 | 0.2405 | 0.0294 |

| 0 | transformer | 1618 | 136 | 0.0841 | 0.7354 | 0.1922 | 0.0441 |

| 1 | cnn | 528 | 132 | 0.2500 | 0.8567 | 0.6481 | 0.2424 |

| 1 | transformer | 528 | 132 | 0.2500 | 0.8305 | 0.6147 | 0.3788 |



This follow-up tests whether the observed HYP recall gap also appears in threshold-free ranking. STTC is the true co-label, not a model prediction. AP is prevalence-sensitive; subgroup differences do not prove that the model relies on STTC cues.



## Autoencoder (separate from classification)



Anomaly = any CD/HYP/MI/STTC label. Reconstruction MSE AUROC=0.7796; AP=0.8374; prevalence=0.5741.

The AE neither supplies features to the Transformer nor gates its predictions in this evaluation.



## Shared high-confidence disagreements with labels



| ecg_id | class | kind | true_labels | cnn_probability | transformer_probability |

| --- | --- | --- | --- | --- | --- |

| 10045 | CD | FN | CD,HYP | 0.0207 | 0.0146 |

| 11300 | CD | FN | CD | 0.0221 | 0.0142 |

| 12026 | CD | FN | CD | 0.0138 | 0.0379 |

| 15563 | CD | FP | MI | 0.9927 | 0.9347 |

| 15626 | CD | FP | MI | 0.9762 | 0.9212 |

| 5306 | CD | FP | HYP,MI | 0.9548 | 0.9308 |

| 16303 | HYP | FN | HYP | 0.0119 | 0.0133 |

| 4986 | HYP | FN | HYP | 0.0122 | 0.0168 |

| 10045 | HYP | FN | CD,HYP | 0.0129 | 0.0191 |

| 11133 | HYP | FP | STTC | 0.7771 | 0.8376 |

| 15763 | HYP | FP | CD,STTC | 0.6869 | 0.6375 |

| 3433 | HYP | FP | STTC | 0.6177 | 0.5946 |

| 12191 | MI | FN | MI | 0.0148 | 0.0213 |

| 14110 | MI | FN | MI | 0.0240 | 0.0462 |

| 11671 | MI | FN | MI | 0.0490 | 0.0218 |

| 13820 | MI | FP | CD | 0.9889 | 0.9851 |

| 7767 | MI | FP | CD,HYP,STTC | 0.9514 | 0.8679 |

| 16706 | MI | FP | CD,HYP | 0.8917 | 0.8705 |

| 4958 | NORM | FN | NORM | 0.0019 | 0.0277 |

| 10774 | NORM | FN | NORM | 0.0147 | 0.0448 |

| 14235 | NORM | FN | NORM | 0.0349 | 0.0294 |

| 18141 | NORM | FP | HYP | 0.9847 | 0.9548 |

| 14110 | NORM | FP | MI | 0.9882 | 0.9507 |

| 6319 | NORM | FP | HYP | 0.9764 | 0.9547 |

| 6058 | STTC | FN | STTC | 0.0136 | 0.0169 |

| 15417 | STTC | FN | STTC | 0.0243 | 0.0289 |

| 20791 | STTC | FN | STTC | 0.0131 | 0.0438 |

| 12615 | STTC | FP | MI | 0.9591 | 0.9607 |

| 10306 | STTC | FP | CD | 0.9614 | 0.9555 |

| 3642 | STTC | FP | HYP | 0.9505 | 0.9534 |



These are disagreements with dataset labels, not adjudicated clinical errors. ECG reports and waveforms require expert review before inferring label mistakes.



![Class metrics](../../../../outputs/reference/baselines/record_zscore/class_metrics.png)



![Shared FN](../../../../outputs/reference/baselines/record_zscore/shared_fn_example.png)



![Shared FP](../../../../outputs/reference/baselines/record_zscore/shared_fp_example.png)
