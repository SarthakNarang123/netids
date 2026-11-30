# netids: intrusion detection that is honest about transfer

Detecting attacks in network flow records (UNSW-NB15, real packet captures of a lab testbed
with generated attack traffic). Models train on the **January 2015** capture and are tested on
the **February 2015** capture, and the result is compared with the usual random row split.

![Leakage control](results/figures/leakage_inflation.png)

## Findings

1. **Ranking transfers; the alert threshold does not.** Gradient boosting keeps PR-AUC 0.995
   on the unseen capture, but a threshold set for 1% false positives on January flags
   **20.3%** of benign February flows. With a random row split the same procedure gives 1.0%.
2. **The false alarms have a clear signature.** 82% of them have source TTL 60 and are mostly
   UDP DNS flows, a pattern almost absent from the January validation window.
3. **Two TTL-derived columns carry the model.** A depth-3 tree on source TTL alone reaches
   PR-AUC 0.901. TTL here reflects how the testbed was wired, not what an attack does.
4. **Row mixing flatters the operating point more than the ranking.** On identical February
   rows, adding February data to training moves boosting from 0.66% to 0.21% FPR at 95%
   detection; PR-AUC only moves from 0.995 to 0.998. (Mixed training also has more attack
   examples, so this is not purely leakage.)
5. **Anomaly detectors trained on benign traffic are far weaker.** At a true 1% test FPR the
   autoencoder detects 36% of attacks and the Isolation Forest 8%.
6. **Fuzzers are the hardest class** for supervised models (about 60-66% recall at 1% FPR).

## Results: train January, test February (3 seeds)

| Model | PR-AUC | FPR at 95% detection | Test FPR at threshold set on January |
|---|---|---|---|
| Gradient boosting | 0.995 | 0.66% | 20.3% |
| Logistic regression | 0.994 | 0.88% | 18.6% |
| Random forest | 0.989 | 0.58% | 21.1% |
| TTL-only rule (baseline) | 0.901 | 2.99% | 3.3% |
| Autoencoder (benign only) | 0.824 | 11.97% | 18.3% |
| Isolation forest (benign only) | 0.552 | 21.38% | 20.1% |

Random ranking would score 0.193 PR-AUC. All other protocols, spreads and ablations:
[results/summary.md](results/summary.md).

![Per-class recall](results/figures/per_class_recall.png)

![Importance](results/figures/importance.png)

## Data

[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (Moustafa & Slay, 2015),
free for academic research use. `experiments/download.py` fetches it from a **third-party
Hugging Face mirror** (`Mouwiya/UNSW-NB15`) and verifies checksums. The mirror holds
2,280,090 of the 2,540,044 published flows; I could not establish which rows are missing, so
numbers here are not directly comparable with work on the full release. Raw data is not
committed.

## How it works

![Pipeline](results/figures/pipeline.png)

IP addresses, ports and timestamps are excluded from the inputs; encoders are fitted on
training rows only; the threshold comes from validation data, never from test.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python experiments\download.py
.venv\Scripts\python experiments\prepare.py
.venv\Scripts\python experiments\run.py              # about 40 min on 2 threads; resumable
.venv\Scripts\python experiments\artifacts.py
.venv\Scripts\python experiments\threshold_study.py
.venv\Scripts\python experiments\importance.py
.venv\Scripts\python experiments\make_results.py
```

## Limitations

- One testbed, two captures, simulated attacks. Nothing here estimates performance on a real
  network.
- All attacks come from four source hosts, and in January they all occur in the first part of
  the capture, so a time-ordered validation window contains no attacks.
- 300,000 training flows per run; default-style hyperparameters, no tuning.
- Three seeds vary sampling and model randomness, not the captures.

## Repo map

`src/netids/` library, `tests/`, `experiments/` scripts behind every number, `results/`,
[report](report/netids-report.pdf), [one-pager](onepager/netids-onepager.pdf),
[lab notes](docs/notes.md).
