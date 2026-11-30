// Every number comes from results/ (summary.json, thresholds.json, artifacts.json).
#import "../../_templates/onepager.typ": *

#show: onepager.with(
  name: "netids",
  subtitle: "Intrusion Detection Tested Across Captures",
  role: "Solo project",
  focus: ("Distribution shift", "Leakage control", "Anomaly detection", "Model explanation"),
  tools: ("Python", "pandas", "scikit-learn", "NumPy", "Matplotlib", "pytest", "Typst"),
  repo: "https://github.com/SarthakNarang123/netids",
)

#columns(2, gutter: 14pt)[
  #op-section("Concept")[
    A detector trained on one day's traffic must work on another's. I train on the January 2015
    capture of *UNSW-NB15* (testbed traffic with generated attacks; 2.28 M flows used from a
    third-party mirror) and test on the February capture.
  ]

  #op-section("Technical approach")[
    Logistic regression, random forest and gradient boosting, plus an Isolation Forest and an
    autoencoder fitted to benign flows only, against a TTL-only baseline. Addresses, ports and
    time are excluded; thresholds come from validation data. A paired control scores identical
    February rows with and without February training data. Sampled Shapley values and
    permutation importance explain the model.
  ]

  #figure(image("../results/figures/pipeline.png", width: 100%), caption: [Primary protocol.])

  #figure(image("../results/figures/importance.png", width: 100%),
    caption: [Two TTL-derived columns dominate.])

  #figure(image("../results/figures/sttl.png", width: 94%),
    caption: [The artifact: source TTL almost separates the classes.])

  #colbreak()

  #op-section("Measured")[
    #measured(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
      header: ("Jan → Feb, 3 seeds", "PR-AUC", "FPR@95", "Real FPR"),
      [Gradient boosting], [0.995], [0.66%], [20.3%],
      [Logistic regression], [0.994], [0.88%], [18.6%],
      [Random forest], [0.989], [0.58%], [21.1%],
      [TTL-only rule], [0.901], [2.99%], [3.3%],
      [Autoencoder (benign only)], [0.824], [11.97%], [18.3%],
      [Isolation forest (benign only)], [0.552], [21.38%], [20.1%],
    )
    #text(7.6pt, fill: op-muted)[Random ranking: PR-AUC 0.193. FPR\@95: false-positive rate at 95% detection. Real FPR: at a threshold set for 1% on January.]
  ]

  #figure(image("../results/figures/leakage_inflation.png", width: 100%),
    caption: [Leakage control on identical test rows.])

  #figure(image("../results/figures/ablation.png", width: 94%),
    caption: [Feature ablation.])

  #op-section("Findings")[
    Ranking transfers, the operating point does not: the 1% budget becomes about 20%, mostly
    from a benign TTL-60 DNS pattern. A random row split gives 1.0%. Fuzzers are the hardest
    class (about 60–66% recall at a true 1% FPR).
  ]
]

#core-math(
  ($ F_m (x) = F_(m-1) (x) + eta h_m (x) $, [boosting stage (`models.py`)]),
  ($ s(x) = 2^(-E[h(x)] slash c(n)) $, [isolation score (`models.py`)]),
  ($ tau = min {t : P(s > t | y = 0) <= 0.01} $, [alert threshold (`metrics.py`)]),
  ($ phi_j = bb(E)_(pi, z) [f(x_(S union j), z) - f(x_S, z)] $, [sampled Shapley value (`shapley.py`)]),
)
#v(-2pt)
#demonstrates[evaluation design that separates ranking from deployable behaviour, leakage and
artifact auditing, and reporting what fails as measured.]
