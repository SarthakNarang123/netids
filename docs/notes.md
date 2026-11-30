# Lab notebook

## 2026-11-30

**Data source.** First tried `rdpahalavan/UNSW-NB15` (flow file): 2,059,415 rows with far
fewer Generic attacks than published, so dropped it. Used `Mouwiya/UNSW-NB15`: 2,280,090 rows,
original column names and label spellings, still short of the published 2,540,044.

**Cleaning.** Hexadecimal ports, `Backdoor`/`Backdoors` both present, padded category strings,
blank counters.

**Bug (tests).** Constant columns had a tiny non-zero standard deviation, so standardising
produced +-1 instead of 0. Fixed with a tolerance.

**Surprise: January validation has no attacks.** All January attacks fall in the first two
tenths of the capture. The latest-20% validation window is benign only. Consequences:
- thresholds (which use benign rows only) are still defined, but come from a quiet period;
- the first permutation-importance run on that window gave PR-AUC 0.0. Replaced with January
  flows from the fit period that were not used for fitting.

**Threshold transfer.** Realised February FPR is about 20% instead of 1%. Calibrating on a
random January holdout instead is better on average for some models but swings between seeds
(gradient boosting: 8% to 20%), so the problem is not only the choice of window.

**TTL rule** has only a few distinct scores, so no threshold gives a non-zero alert rate at or
below 1% FPR in some protocols; its "0% detection" entries mean exactly that.

**Not done:** hyperparameter tuning; the autoencoder usually stopped at its 30-iteration cap;
cross-dataset test (CIC-IDS2017); recalibration on a few labelled February flows.

**Shared templates:** used unchanged.

**Publishing.** The permission check blocked the command that included creating the GitHub
repository; publishing waits for the owner's approval.

Update: the repository was later published from the orchestrator session.
