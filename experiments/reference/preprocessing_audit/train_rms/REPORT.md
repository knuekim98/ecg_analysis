# Frozen baseline error analysis: validation fold 9



Preprocessing variant: train-rms-v1.



Records: 2146; patients: 1917. No fold 10 inference or retraining.



## Aggregate scores



| model | macro_auroc | macro_auprc_ap | fmax | fmax_threshold | micro_f1_at_0.5 |

| --- | --- | --- | --- | --- | --- |

| cnn | 0.9177 | 0.7902 | 0.7897 | 0.2715 | 0.7457 |

| transformer | 0.9168 | 0.7959 | 0.7902 | 0.2322 | 0.7422 |



Fmax is optimized on these same validation labels; it is descriptive, not an independent estimate of a deployed threshold. All error counts below use 0.5 without tuning.



## Per-class scores and errors



| model | class | positive | auroc | auprc_ap | fp | fn | precision | recall |

| --- | --- | --- | --- | --- | --- | --- | --- | --- |

| cnn | CD | 495 | 0.9182 | 0.8373 | 49 | 190 | 0.8616 | 0.6162 |

| cnn | HYP | 268 | 0.8937 | 0.6222 | 34 | 177 | 0.7280 | 0.3396 |

| cnn | MI | 540 | 0.9120 | 0.8002 | 164 | 137 | 0.7108 | 0.7463 |

| cnn | NORM | 955 | 0.9363 | 0.9161 | 189 | 115 | 0.8163 | 0.8796 |

| cnn | STTC | 528 | 0.9282 | 0.7753 | 102 | 191 | 0.7677 | 0.6383 |

| transformer | CD | 495 | 0.9162 | 0.8363 | 44 | 196 | 0.8717 | 0.6040 |

| transformer | HYP | 268 | 0.8953 | 0.6452 | 82 | 128 | 0.6306 | 0.5224 |

| transformer | MI | 540 | 0.9097 | 0.8019 | 57 | 254 | 0.8338 | 0.5296 |

| transformer | NORM | 955 | 0.9365 | 0.9144 | 215 | 98 | 0.7994 | 0.8974 |

| transformer | STTC | 528 | 0.9262 | 0.7816 | 102 | 171 | 0.7778 | 0.6761 |



## Paired patient bootstrap



95% percentile intervals, seed 42, 500 paired resamples:



- cnn: [0.9110, 0.9247]

- transformer: [0.9099, 0.9240]

- transformer_minus_cnn: [-0.0044, 0.0033]



These intervals reflect validation patient sampling, not variability across training seeds.



## Shared and model-specific errors



| class | both_wrong | cnn_only_wrong | transformer_only_wrong | both_correct |

| --- | --- | --- | --- | --- |

| CD | 188 | 51 | 52 | 1855 |

| HYP | 155 | 56 | 55 | 1880 |

| MI | 178 | 123 | 133 | 1712 |

| NORM | 218 | 86 | 95 | 1747 |

| STTC | 205 | 88 | 68 | 1785 |



## Subgroups



| group | model | n | label_error_rate | any_label_error_rate | positive_class_recall |

| --- | --- | --- | --- | --- | --- |

| single_label | cnn | 1637 | 0.0992 | 0.3268 | — |

| single_label | transformer | 1637 | 0.0966 | 0.2975 | — |

| multiple_labels | cnn | 509 | 0.2106 | 0.7112 | — |

| multiple_labels | transformer | 509 | 0.2185 | 0.7466 | — |

| noise_annotated | cnn | 528 | 0.1390 | 0.4508 | — |

| noise_annotated | transformer | 528 | 0.1428 | 0.4470 | — |

| no_noise_annotation | cnn | 1618 | 0.1213 | 0.4073 | — |

| no_noise_annotation | transformer | 1618 | 0.1199 | 0.3900 | — |

| extra_beats_annotated | cnn | 187 | 0.1487 | 0.5401 | — |

| extra_beats_annotated | transformer | 187 | 0.1615 | 0.5348 | — |

| pacemaker_annotated | cnn | 2 | 0.2000 | 1.0000 | — |

| pacemaker_annotated | transformer | 2 | 0.2000 | 1.0000 | — |

| baseline_drift | cnn | 226 | 0.1487 | 0.4690 | — |

| baseline_drift | transformer | 226 | 0.1522 | 0.4602 | — |

| static_noise | cnn | 321 | 0.1315 | 0.4299 | — |

| static_noise | transformer | 321 | 0.1340 | 0.4206 | — |

| burst_noise | cnn | 47 | 0.1574 | 0.4681 | — |

| burst_noise | transformer | 47 | 0.1489 | 0.4894 | — |

| electrodes_problems | cnn | 4 | 0.2000 | 0.7500 | — |

| electrodes_problems | transformer | 4 | 0.3000 | 1.0000 | — |

| HYP+_STTC- | cnn | 136 | — | — | 0.1544 |

| HYP+_STTC+ | cnn | 132 | — | — | 0.5303 |

| STTC+_HYP- | cnn | 396 | — | — | 0.5859 |

| STTC+_HYP+ | cnn | 132 | — | — | 0.7955 |

| MI+_STTC- | cnn | 395 | — | — | 0.7089 |

| MI+_STTC+ | cnn | 145 | — | — | 0.8483 |

| HYP+_STTC- | transformer | 136 | — | — | 0.2868 |

| HYP+_STTC+ | transformer | 132 | — | — | 0.7652 |

| STTC+_HYP- | transformer | 396 | — | — | 0.5960 |

| STTC+_HYP+ | transformer | 132 | — | — | 0.9167 |

| MI+_STTC- | transformer | 395 | — | — | 0.5190 |

| MI+_STTC+ | transformer | 145 | — | — | 0.5586 |



Subgroups overlap. No quality annotation means no recorded annotation, not proven clean signals. Differences may reflect diagnosis mix, prevalence and group size, rather than a causal quality effect.



## Exploratory HYP ranking within STTC strata



| STTC_label | model | n | HYP_positive | prevalence | auroc | auprc_ap | recall_at_0.5 |

| --- | --- | --- | --- | --- | --- | --- | --- |

| 0 | cnn | 1618 | 136 | 0.0841 | 0.8595 | 0.4058 | 0.1544 |

| 0 | transformer | 1618 | 136 | 0.0841 | 0.8594 | 0.4392 | 0.2868 |

| 1 | cnn | 528 | 132 | 0.2500 | 0.9179 | 0.7960 | 0.5303 |

| 1 | transformer | 528 | 132 | 0.2500 | 0.9224 | 0.8121 | 0.7652 |



This follow-up tests whether the observed HYP recall gap also appears in threshold-free ranking. STTC is the true co-label, not a model prediction. AP is prevalence-sensitive; subgroup differences do not prove that the model relies on STTC cues.



## Autoencoder (separate from classification)



Anomaly = any CD/HYP/MI/STTC label. Reconstruction MSE AUROC=0.7265; AP=0.7764; prevalence=0.5741.

The AE neither supplies features to the Transformer nor gates its predictions in this evaluation.



## Shared high-confidence disagreements with labels



| ecg_id | class | kind | true_labels | cnn_probability | transformer_probability |

| --- | --- | --- | --- | --- | --- |

| 10045 | CD | FN | CD,HYP | 0.0042 | 0.0065 |

| 11300 | CD | FN | CD | 0.0107 | 0.0059 |

| 7419 | CD | FN | CD | 0.0051 | 0.0119 |

| 5863 | CD | FP | MI | 0.9377 | 0.8644 |

| 9673 | CD | FP | STTC | 0.9225 | 0.8466 |

| 866 | CD | FP | NORM | 0.9652 | 0.7129 |

| 8251 | HYP | FN | CD,HYP | 0.0027 | 0.0066 |

| 10045 | HYP | FN | CD,HYP | 0.0053 | 0.0057 |

| 10761 | HYP | FN | HYP,MI | 0.0140 | 0.0099 |

| 6816 | HYP | FP | STTC | 0.9967 | 0.8700 |

| 10452 | HYP | FP | CD,MI | 0.9738 | 0.8720 |

| 12209 | HYP | FP | MI | 0.8962 | 0.9388 |

| 3495 | MI | FN | CD,MI | 0.0091 | 0.0151 |

| 12191 | MI | FN | MI | 0.0317 | 0.0137 |

| 5306 | MI | FN | HYP,MI | 0.0238 | 0.0226 |

| 7304 | MI | FP | CD | 0.9989 | 0.8816 |

| 20102 | MI | FP | CD | 0.9716 | 0.8639 |

| 3401 | MI | FP | STTC | 0.9635 | 0.8285 |

| 6329 | NORM | FN | NORM,STTC | 0.0048 | 0.0231 |

| 4958 | NORM | FN | NORM | 0.0024 | 0.0473 |

| 4950 | NORM | FN | NORM | 0.0171 | 0.0397 |

| 10045 | NORM | FP | CD,HYP | 0.9872 | 0.9805 |

| 14110 | NORM | FP | MI | 0.9783 | 0.9856 |

| 11300 | NORM | FP | CD | 0.9503 | 0.9836 |

| 20791 | STTC | FN | STTC | 0.0066 | 0.0166 |

| 6058 | STTC | FN | STTC | 0.0209 | 0.0082 |

| 9789 | STTC | FN | STTC | 0.0205 | 0.0361 |

| 3642 | STTC | FP | HYP | 0.9930 | 0.9858 |

| 1451 | STTC | FP | HYP | 0.9903 | 0.9483 |

| 5208 | STTC | FP | HYP | 0.9714 | 0.9557 |



These are disagreements with dataset labels, not adjudicated clinical errors. ECG reports and waveforms require expert review before inferring label mistakes.



![Class metrics](../../../../outputs/reference/baselines/train_rms/class_metrics.png)



![Shared FN](../../../../outputs/reference/baselines/train_rms/shared_fn_example.png)



![Shared FP](../../../../outputs/reference/baselines/train_rms/shared_fp_example.png)
