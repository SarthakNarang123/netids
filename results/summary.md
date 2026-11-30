### Train January, test February (primary)

| Model | PR-AUC (mean ± std, 3 seeds) | ROC-AUC | FPR @ 95% detection | Detection at val-set 1% FPR | Realised test FPR |
|---|---|---|---|---|---|
| Gradient boosting | 0.995 ± 0.000 | 0.9989 | 0.66% | 100.0% | 20.27% |
| Random forest | 0.989 ± 0.001 | 0.9980 | 0.58% | 100.0% | 21.08% |
| Logistic regression | 0.994 ± 0.000 | 0.9985 | 0.88% | 100.0% | 18.63% |
| Autoencoder (benign only) | 0.824 ± 0.039 | 0.9675 | 11.97% | 98.8% | 18.25% |
| Isolation forest (benign only) | 0.552 ± 0.041 | 0.8916 | 21.38% | 88.9% | 20.11% |
| TTL-only rule | 0.901 ± 0.000 | 0.9869 | 2.99% | 100.0% | 3.31% |

Attack prevalence in this test set (PR-AUC of a random ranking): 0.193.

### Train February, test January

| Model | PR-AUC (mean ± std, 3 seeds) | ROC-AUC | FPR @ 95% detection | Detection at val-set 1% FPR | Realised test FPR |
|---|---|---|---|---|---|
| Gradient boosting | 0.986 ± 0.000 | 0.9997 | 0.23% | 97.0% | 0.27% |
| Random forest | 0.985 ± 0.000 | 0.9997 | 0.23% | 94.8% | 0.23% |
| Logistic regression | 0.975 ± 0.001 | 0.9995 | 0.28% | 88.2% | 0.14% |
| TTL-only rule | 0.812 ± 0.000 | 0.9976 | 0.49% | 0.0% | 0.00% |

Attack prevalence in this test set (PR-AUC of a random ranking): 0.020.

### Leakage control: January + half of February, test other half

| Model | PR-AUC (mean ± std, 3 seeds) | ROC-AUC | FPR @ 95% detection | Detection at val-set 1% FPR | Realised test FPR |
|---|---|---|---|---|---|
| Gradient boosting | 0.998 ± 0.000 | 0.9995 | 0.21% | 99.9% | 2.05% |
| Random forest | 0.998 ± 0.000 | 0.9996 | 0.19% | 99.9% | 2.07% |
| Logistic regression | 0.996 ± 0.000 | 0.9990 | 0.60% | 99.5% | 2.07% |
| Autoencoder (benign only) | 0.825 ± 0.071 | 0.9760 | 4.74% | 29.0% | 1.31% |
| Isolation forest (benign only) | 0.696 ± 0.014 | 0.9564 | 8.37% | 4.4% | 1.16% |
| TTL-only rule | 0.901 ± 0.000 | 0.9868 | 2.96% | 0.0% | 0.00% |

Attack prevalence in this test set (PR-AUC of a random ranking): 0.194.

### Random row split over both captures

| Model | PR-AUC (mean ± std, 3 seeds) | ROC-AUC | FPR @ 95% detection | Detection at val-set 1% FPR | Realised test FPR |
|---|---|---|---|---|---|
| Gradient boosting | 0.998 ± 0.000 | 0.9997 | 0.14% | 99.7% | 1.00% |
| Random forest | 0.998 ± 0.000 | 0.9997 | 0.13% | 99.7% | 1.00% |
| Logistic regression | 0.995 ± 0.000 | 0.9994 | 0.39% | 98.8% | 0.99% |
| TTL-only rule | 0.893 ± 0.003 | 0.9926 | 1.65% | 0.0% | 0.00% |

Attack prevalence in this test set (PR-AUC of a random ranking): 0.111.

### Same February half, with and without February rows in training

| Model | PR-AUC Jan only | PR-AUC mixed | FPR@95 Jan only | FPR@95 mixed |
|---|---|---|---|---|
| Gradient boosting | 0.995 | 0.998 | 0.66% | 0.21% |
| Random forest | 0.989 | 0.998 | 0.59% | 0.19% |
| Logistic regression | 0.994 | 0.996 | 0.88% | 0.60% |
| Autoencoder (benign only) | 0.823 | 0.825 | 12.02% | 4.74% |
| Isolation forest (benign only) | 0.552 | 0.696 | 21.39% | 8.37% |
| TTL-only rule | 0.901 | 0.901 | 2.99% | 2.96% |

### Feature ablation

| Model | Features | PR-AUC Jan→Feb | PR-AUC mixed | FPR@95 Jan→Feb |
|---|---|---|---|---|
| Gradient boosting | with_ids | 0.996 ± 0.001 | 0.999 | 0.55% |
| Gradient boosting | flow | 0.995 ± 0.000 | 0.998 | 0.66% |
| Gradient boosting | no_ttl | 0.994 ± 0.000 | 0.998 | 0.95% |
| Gradient boosting | no_ttl_ct | 0.994 ± 0.000 | 0.998 | 0.95% |
| Logistic regression | with_ids | 0.995 ± 0.000 | 0.996 | 0.84% |
| Logistic regression | flow | 0.994 ± 0.000 | 0.996 | 0.88% |
| Logistic regression | no_ttl | 0.713 ± 0.018 | 0.848 | 14.67% |
| Logistic regression | no_ttl_ct | 0.810 ± 0.012 | 0.831 | 7.00% |

Total fit-and-score time of all runs: 40.2 min.
