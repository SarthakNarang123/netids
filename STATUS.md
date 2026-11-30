# netids status (2026-11-30)

Repo: https://github.com/SarthakNarang123/netids (public). Created and first pushed from the
orchestrator session; checked here: visibility public, `main` at bf839ef.

## Headline results (train January, test February, 3 seeds)
- Gradient boosting PR-AUC 0.995, FPR at 95% detection 0.66%.
- A threshold set for 1% FPR on January flags 20.3% of benign February flows (random split: 1.0%).
- TTL-only rule PR-AUC 0.901. Autoencoder 0.824, Isolation Forest 0.552.

## Caveats to keep with any summary
- Third-party mirror with 2,280,090 of the 2,540,044 published flows.
- Testbed data with generated attacks.
- Random-split inflation in PR-AUC is small (0.995 to 0.998); the gap is mainly operational.
- The mixed protocol changes both leakage and the number of attack examples.
- No hyperparameter tuning.

## Files
`results/summary.md` and `results/*.json`, `results/figures/`, `report/netids-report.pdf`
(12 pages), `onepager/netids-onepager.pdf`, `README.md`, `docs/notes.md`.

## Next steps
Recalibration on recent benign flows, CIC-IDS2017 cross-dataset test, deduplicated and
attack-count-matched leakage control.
