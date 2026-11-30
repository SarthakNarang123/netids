// Compile from the repo root with the Typst root set to the portfolio folder (see README of
// ../_templates). Tables read results/*.json.
#import "../../_templates/report.typ": *

#let S = json("../results/summary.json")
#let D = json("../results/dataset.json")
#let A = json("../results/artifacts.json")
#let T = json("../results/thresholds.json")
#let num(x, d: 3) = {
  let s = str(calc.round(x, digits: d))
  if d > 0 {
    if not s.contains(".") { s += "." }
    s += "0" * (d - (s.len() - s.position(".") - 1))
  }
  s
}
#let pc(x, d: 1) = num(100 * x, d: d) + "%"
#let run(p, m, v: "flow") = S.at(p + "|" + v + "|" + m)
#let avg(a) = a.sum() / a.len()
#let models = (("grad_boost", "Gradient boosting"), ("random_forest", "Random forest"),
  ("logreg", "Logistic regression"), ("autoencoder", "Autoencoder"),
  ("iso_forest", "Isolation forest"), ("ttl_rule", "TTL-only rule"))
#let fig(name, w, cap) = figure(image("../results/figures/" + name + ".png", width: w), caption: cap)

#show: report.with(
  title: "netids",
  subtitle: "Network intrusion detection tested across captures",
  author: "Sarthak Narang",
  date: "November 2026",
  repo: "https://github.com/SarthakNarang123/netids",
  abstract: [
    Detectors for attack traffic in UNSW-NB15 flow records are trained on a January 2015
    capture and tested on a February 2015 capture. Gradient boosting ranks the unseen capture
    almost as well as under a random row split (PR-AUC
    #num(run("capture_ab", "grad_boost").test.pr_auc.mean) against
    #num(run("random", "grad_boost").test.pr_auc.mean)). The operating point does not
    transfer: a threshold chosen for 1% false positives flags
    #pc(run("capture_ab", "grad_boost").test.test_fpr.mean) of benign February flows. Two
    TTL-derived columns supply most of what the model uses, and a tree that sees only the
    source TTL reaches PR-AUC #num(run("capture_ab", "ttl_rule").test.pr_auc.mean). Detectors
    trained on benign traffic alone are much weaker.
  ],
  keywords: ("intrusion detection", "distribution shift", "data leakage", "UNSW-NB15"),
)

= Motivation

An intrusion detector is fitted on yesterday's traffic and run on tomorrow's. A common
shortcut in coursework and papers is to shuffle all flows and split rows at random, which puts
near-identical flows from the same sessions on both sides. This project measures what changes
when the test data comes from a separate capture, which metrics hide the change, and what the
models actually use. The questions are:

+ How well do supervised and benign-only detectors transfer between captures?
+ How much does a random row split flatter them?
+ Does a false-positive budget set in advance hold on new traffic?
+ Which features carry the decision, and are they properties of attacks or of the testbed?

= Data

== Source

UNSW-NB15 @moustafa2015 was produced at UNSW Canberra by mixing generated attack traffic
with normal traffic in a testbed and extracting flow records with Argus, Bro-IDS and custom
scripts. It is real captured traffic from a controlled environment, not traffic from a
production network. The authors make it free for academic research use.

The files come from a third-party mirror and hold #D.rows of the
#D.published_rows published flows. Which rows are missing could not be established, so the
numbers here should not be compared directly with results on the full release. Checksums of
the files used are committed.

== Two captures

#figure(
  result-table(columns: 3, align: (left, right, right), header: ("Day (UTC)", "Flows", "Attack flows"),
    ..D.by_day.pairs().map(((d, v)) => (d, str(v.rows), str(v.attacks))).flatten()),
  caption: [Records by day. The January capture runs past midnight.])

#figure(
  result-table(columns: 3, align: (left, right, right), header: ("Class", "January", "February"),
    ..D.class_by_capture.pairs().map(((c, v)) => (c, str(v.at(0)), str(v.at(1)))).flatten()),
  caption: [Class counts. February has far more attacks, particularly of the Generic class.])

All January attacks fall within the first two tenths of that capture's rows by start time:
the ten equal time-ordered slices contain
#T.january_deciles.map(d => str(d.attacks)).join(", ") attacks.

== Cleaning

Port fields mix decimal and hexadecimal text; category names carry stray spaces and both
`Backdoor` and `Backdoors`; counters that apply only to HTTP or FTP flows are blank. These are
normalised in `data.py`, with blanks set to zero.

= Method

#fig("pipeline", 100%, [The primary protocol.])

== Protocols

- *January to February* (primary): fit on the earlier 80% of January, set the threshold on
  benign flows in the latest 20%, test on all of February.
- *February to January*: the reverse.
- *Mixed* (leakage control): the January fit rows plus a random half of February form the
  training pool; test on the other February half. The January-only models are scored on that
  same half, so the two differ only in training data.
- *Random*: a conventional random row split over both captures.

Each run samples 300,000 training flows. Three seeds vary the sample, the random splits and
model randomness. Source and destination addresses, ports and timestamps are never inputs
(except in one ablation). Categorical codes and scaling statistics come from training rows.

== Detectors

*Logistic regression* on log-compressed, standardised features with one-hot categoricals and
balanced class weights minimises
$ cal(L)(w, b) = sum_i alpha_(y_i) [-y_i log sigma(z_i) - (1 - y_i) log(1 - sigma(z_i))]
  + 1/(2 C) norm(w)^2, quad z_i = w^top x_i + b . $

*Random forest* @breiman2001 averages 100 trees grown on bootstrap samples.

*Gradient boosting* uses histogram splits. At stage $m$ a tree $h_m$ is fitted to the
gradients and Hessians of the log loss and added with a small step,
$F_m (x) = F_(m-1) (x) + eta h_m (x)$ @friedman2001. Internal early stopping is disabled
because it would hold out random training rows.

*Isolation forest* @liu2008 is fitted to benign flows. Anomalies need fewer random splits to
isolate; with $E[h(x)]$ the mean path length and $c(n)$ its expected value for $n$ points, the
score is $s(x) = 2^(-E[h(x)] slash c(n))$.

*Autoencoder*: a 32-8-32 network trained to reproduce benign flows, scored by
$s(x) = 1/d norm(x - hat(x))^2$.

*TTL rule* (baseline): a depth-3 decision tree that sees only the source time-to-live.

== Metrics

Average precision summarises ranking: $"AP" = sum_k (R_k - R_(k-1)) P_k$. Its value for a
random ranking equals the attack prevalence, so it is only comparable between test sets with
similar prevalence @saito2015. *FPR at 95% detection* reads the ROC curve at a recall of
0.95, using test labels; it measures ranking in the region that matters operationally.
*Realised FPR* uses a threshold fixed before seeing the test data: the lowest score exceeded
by at most 1% of benign validation flows.

== Shapley values

The attribution of feature $j$ is its average marginal effect over feature orders
@strumbelj2014,
$ phi_j (x) = bb(E)_(pi, z) [f(x_(S union {j}), z_(overline(S union {j}))) - f(x_S, z_overline(S))] , $
where $S$ is the set of features before $j$ in order $pi$ and $z$ is a background flow. It is
estimated with 40 random orders and January background rows, on 80 February flows for each of
six classes, for the boosted model's log-odds. The implementation is tested against the exact
answer for a linear function and the efficiency identity.

= Results

== Transfer between captures

#let results-table(p) = result-table(
  columns: 5, align: (left, right, right, right, right),
  header: ("Model", "PR-AUC", "FPR @ 95%", "Detection", "Realised FPR"),
  ..models.filter(m => (p + "|flow|" + m.at(0)) in S).map(((k, label)) => {
    let t = run(p, k).test
    (label, num(t.pr_auc.mean) + " ± " + num(t.pr_auc.std), pc(t.fpr_at_95_dr.mean, d: 2),
     pc(t.detection_rate.mean), pc(t.test_fpr.mean, d: 2))
  }).flatten())

#figure(results-table("capture_ab"), caption: [Train January, test February. PR-AUC is mean ±
  standard deviation over three seeds; "detection" and "realised FPR" use the validation
  threshold. Prevalence is #num(run("capture_ab", "logreg").test.prevalence.mean).]) <tab-ab>

#fig("pr_curves", 72%, [Precision-recall on February.])

All three supervised models exceed PR-AUC 0.98. The detection column of @tab-ab looks
excellent only because the threshold is far too permissive on February.

#figure(results-table("capture_ba"), caption: [Train February, test January. Prevalence is
  #num(run("capture_ba", "logreg").test.prevalence.mean), so PR-AUC is not comparable with
  @tab-ab.])

In the reverse direction the threshold errs the other way and is conservative. The failure is
not symmetric: February contains benign traffic types that January's validation window lacks,
whereas the reverse is less true.

== What a random split changes

#figure(results-table("random"), caption: [Random row split over both captures.])

#fig("leakage_inflation", 92%, [Identical February test rows, with and without February rows
  in training.])

For supervised models the ranking inflation is small in PR-AUC terms. It is large where an
operator would feel it: with February rows in training, boosting's FPR at 95% detection falls
from #pc(run("capture_ab", "grad_boost").on_half.fpr_at_95_dr.mean, d: 2) to
#pc(run("mixed", "grad_boost").test.fpr_at_95_dr.mean, d: 2), and the realised FPR is
#pc(run("mixed", "grad_boost").test.test_fpr.mean) instead of about 20%. Mixed training
differs in two ways, which this design does not separate: it contains rows from the same
sessions as the test rows, and it contains many more attack examples.

Duplication is one concrete channel.
#pc(run("mixed", "grad_boost").seen_fraction) of mixed-protocol test rows have a feature
vector that also occurs in the 300,000 training rows, against
#pc(run("capture_ab", "grad_boost").seen_fraction) across captures. On only the unseen rows,
boosting's FPR at 95% detection in the mixed protocol is
#pc(run("mixed", "grad_boost").unseen.fpr_at_95_dr.mean, d: 2). PR-AUC on unseen rows is not
compared, because removing repeats (mostly attacks) changes the prevalence to
#num(run("mixed", "grad_boost").unseen.prevalence.mean).

== The alert threshold does not transfer

#figure(
  result-table(columns: 4, align: (left, right, right, right),
    header: ("Model", "Latest 20% of January", "Random January holdout", "Detection at true 1%"),
    ..models.map(((k, label)) => {
      let r = T.models.at(k)
      let span(key) = {
        let v = r.at(key).map(x => x.test_fpr)
        pc(avg(v)) + " (" + pc(calc.min(..v)) + " to " + pc(calc.max(..v)) + ")"
      }
      (label, span("latest"), span("holdout"), pc(avg(r.oracle.map(x => x.detection_rate))))
    }).flatten()),
  caption: [Realised February FPR (mean and range over seeds) for a 1% target set on two kinds
  of January benign flows, and detection when the threshold is set on February benign flows
  themselves. The last column is an oracle and cannot be deployed. The TTL rule has no
  threshold at or below 1%.]) <tab-thr>

Neither calibration set delivers the budget. A random January holdout does better on average
for some models, but its result swings widely between seeds, which indicates a threshold
sitting on a steep part of the benign score distribution.

#let profile = T.false_alarm_profile
#figure(
  result-table(columns: 3, align: (left, right, right),
    header: ("Property", "February false alarms", "January validation (benign)"),
    ..(("sttl", "60.0"), ("proto", "udp"), ("state", "int"), ("service", "dns")).map(((c, v)) => (
      c + " = " + v.trim(".0", at: end), pc(profile.at(c).false_alarms.at(v)),
      if v in profile.at(c).january_validation { pc(profile.at(c).january_validation.at(v)) } else { "below 0.2%" },
    )).flatten()),
  caption: [Profile of boosting's false alarms (seed 0).])

Most false alarms share a TTL of 60 and look like UDP DNS exchanges, a combination rare in the
calibration window. A plausible reading is that a model leaning on TTL treats an unfamiliar
TTL as suspicious, although removing TTL does not reliably fix the false-alarm rate
(@tab-abl). The practical remedy is recalibration on recent benign traffic from the deployment network; this
project does not test how many flows that takes.

== Per-class recall

#fig("per_class_recall", 100%, [Recall by attack class at a true 1% February FPR.])

At a matched false-positive rate, Fuzzers are clearly hardest for supervised models. Fuzzing
sends malformed or random input to services, so its flows can resemble ordinary requests; that
explanation is plausible but untested. Worm results rest on 24 training and 126 test flows and
should not be read closely. Benign-only detectors find few attacks at this budget. Their
premise, that attacks are the unusual flows, appears weak here, plausibly because February's attacks are numerous and
repetitive, and unfamiliar benign traffic is more unusual than they are.

= Ablations

#fig("ablation", 95%, [PR-AUC by feature set.])

#figure(
  result-table(columns: 5, align: (left, left, right, right, right),
    header: ("Model", "Features", "PR-AUC", "FPR @ 95%", "Realised FPR"),
    ..(("grad_boost", "Boosting"), ("logreg", "LogReg")).map(((m, label)) =>
      (("with_ids", "+ addresses, ports"), ("flow", "flow (default)"), ("no_ttl", "no TTL"),
       ("no_ttl_ct", "no TTL, no ct_*")).map(((v, name)) => {
        let t = run("capture_ab", m, v: v).test
        (label, name, num(t.pr_auc.mean), pc(t.fpr_at_95_dr.mean, d: 2), pc(t.test_fpr.mean))
      })).flatten()),
  caption: [Feature ablation, January to February.]) <tab-abl>

*Identifiers* add almost nothing because the task is already close to saturated. *Removing
TTL* barely affects boosting's ranking: other columns, chiefly destination load, take over.
Logistic regression loses much more without TTL, so it cannot use the replacement signal as
well. A high
score after removing a known artifact therefore does not show that the remaining signal is
free of artifacts. Realised FPR varies strongly with the feature set and between seeds, for
the reason given above.

= What the model keys on

#fig("importance", 100%, [Permutation importance (three seeds) and mean absolute Shapley value
  (seed 0).])

Source TTL and `ct_state_ttl` (a count derived from state and TTL ranges) dominate both
measures. In Shapley terms they push every sampled attack class toward "attack" by several
units of log-odds, far more than any other column. Permutation importance understates
features that duplicate each other, which is why the two TTL columns' separate drops should be
read together.

== Dataset artifacts

#fig("sttl", 90%, [Source TTL by class. The classes barely overlap.])

#figure(
  result-table(columns: 3, align: (left, right, right),
    header: ("Single column", "ROC-AUC January", "ROC-AUC February"),
    ..A.single_feature_auc.slice(0, 5).map(r => (r.feature, num(r.auc_jan), num(r.auc_feb))).flatten()),
  caption: [Separability of attacks by one numeric column, direction fixed on January.])

- *TTL.* Time-to-live reflects the starting value set by the sending host and the number of
  hops. Attack traffic mostly arrives with 254 and benign traffic with 31, which describes how
  this testbed was built.
- *Hosts.* All attack flows come from #A.attack_source_hosts.n_hosts source addresses. Those
  addresses also send #A.attack_source_hosts.benign_rows_from_top4 benign flows.
- *Duplicates.* #A.duplicates.exact_raw records are exact repeats of an earlier record in the
  files used, and #A.duplicates.feature_repeats repeat an earlier model-input vector
  (#pc(A.duplicates.feature_repeats_attack / A.duplicates.attacks) of attacks).
  #A.duplicates.vectors_with_both_labels distinct vectors appear with both labels. Whether the
  exact repeats are in the original release or introduced by the mirror was not checked.
- *Timing.* January's attacks are confined to the start of the capture, so time within the
  capture is confounded with the label.

= Failure analysis

- A time-ordered validation split, normally the careful choice, produced a window with no
  attacks and unrepresentative benign traffic. The first permutation-importance run on it
  returned an average precision of zero, which exposed the problem.
- The TTL rule takes only a few score values. In the mixed and random protocols no threshold
  gives a non-zero alert rate at or below 1%, hence its 0% detection there.
- The autoencoder usually reached its iteration cap, and its results vary more between seeds
  than the supervised ones.
- A constant column was first standardised to non-zero values; a unit test caught it.

= Limitations

- One testbed and two captures. Three seeds say nothing about variation across captures.
- Attack traffic is synthetic in origin, and results do not estimate field performance.
- The mirror is incomplete relative to the published dataset.
- No hyperparameter search; 300,000 training flows per run.
- The mixed protocol changes both leakage and the amount of attack data.
- Test-label-based metrics (FPR at fixed detection, the oracle threshold) describe ranking,
  not achievable operation.

= Future work

Recalibration with small samples of recent benign traffic; a TTL-free evaluation on a second
dataset such as CIC-IDS2017 @sharafaldin2018, including training on one and testing on the
other; session-level deduplication; matching attack counts in the mixed protocol; and tuned,
longer-trained anomaly detectors.

#bibliography("refs.bib", title: "References", style: "ieee")

#show: appendix

= Settings and reproduction

Random forest: 100 trees, minimum leaf 2, half the rows per tree. Boosting: 150 stages,
learning rate 0.05, 31 leaves, minimum leaf 100, L2 penalty 1. Logistic regression: $C = 1$,
at most 300 iterations. Isolation forest: 200 trees of 4096 rows. Autoencoder: 32-8-32, batch
512, at most 30 epochs, 100,000 benign rows. All runs use at most two threads; fitting and
scoring in the main sweep took #num(S.total_minutes, d: 0) minutes in total.

In `experiments/`, run `download`, `prepare`, `run`, `artifacts`, `threshold_study`,
`importance` and `make_results`; the README lists exact commands.
