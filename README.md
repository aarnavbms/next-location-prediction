# Next Stop: predicting where people check in next

**Live demo: https://aarnavbms.github.io/next-location-prediction/**

Next-location prediction on the real **Foursquare NYC and Tokyo check-in dataset** (TSMC2014, 801k
check-ins), plus **Bangalore** from the same authors' global-scale dataset. Given someone's recent check-ins, the system ranks every venue in the city by how likely it is
to be their next stop. Twelve models are compared, from popularity baselines through Markov chains and a
hierarchical Bayesian model to an LSTM written from scratch in NumPy, and a two-stage gradient-boosted
re-ranker that stacks them. The trained models are exported to the website and run in the browser.

[![The website: build a trip, see the next stop](docs/assets/screenshot.png)](https://aarnavbms.github.io/next-location-prediction/)

![Model comparison](outputs/figures/results_models.png)

<!-- three-models:start -->
## Results: three models with Markov built in (held-out test period)

Markov transitions (how often people move from place A to place B) are not a separate model: they are a level of the hierarchical Bayesian model, an input of the LSTM (other people's transitions from the current place, with each user's own transitions removed so training can't see the answer) and a member of the ensemble. Each model ranks every venue in the city and is scored on the K venues it ranks highest.

* **Accuracy@K**: share of test check-ins whose real next venue is in the top K.
* **Recall@K / Precision@K**: per venue, then averaged over venues (macro), like a classification report.
* **AUC**: area under the ROC curve of the rule "predict the top K", K = 1 … V; the chance the real venue is scored above a random wrong one.

| City | Model | Acc@5 | Prec@5 | Rec@5 | Acc@10 | Prec@10 | Rec@10 | Acc@20 | Prec@20 | Rec@20 | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| New York | M1 Bayesian (hierarchical Markov) | 0.588 | 0.086 | 0.412 | 0.703 | 0.066 | 0.525 | 0.785 | 0.049 | 0.614 | 0.9348 |
|  | M2 LSTM + Markov | 0.598 | 0.115 | 0.409 | 0.696 | 0.089 | 0.494 | 0.752 | 0.076 | 0.546 | 0.9365 |
|  | **M3 Ensemble (LSTM + Bayesian + Markov)** | 0.607 | 0.097 | 0.423 | 0.715 | 0.071 | 0.531 | 0.788 | 0.053 | 0.614 | 0.9405 |
| Tokyo | M1 Bayesian (hierarchical Markov) | 0.516 | 0.074 | 0.369 | 0.628 | 0.051 | 0.482 | 0.720 | 0.035 | 0.584 | 0.9670 |
|  | M2 LSTM + Markov | 0.548 | 0.101 | 0.358 | 0.636 | 0.066 | 0.439 | 0.703 | 0.044 | 0.503 | 0.9650 |
|  | **M3 Ensemble (LSTM + Bayesian + Markov)** | 0.555 | 0.103 | 0.367 | 0.649 | 0.067 | 0.457 | 0.724 | 0.045 | 0.534 | 0.9726 |
| Bangalore | M1 Bayesian (hierarchical Markov) | 0.673 | 0.128 | 0.515 | 0.783 | 0.095 | 0.635 | 0.839 | 0.063 | 0.705 | 0.9231 |
|  | M2 LSTM + Markov | 0.708 | 0.127 | 0.543 | 0.774 | 0.087 | 0.609 | 0.823 | 0.072 | 0.677 | 0.9083 |
|  | **M3 Ensemble (LSTM + Bayesian + Markov)** | 0.706 | 0.134 | 0.537 | 0.795 | 0.093 | 0.645 | 0.843 | 0.060 | 0.708 | 0.9245 |

![ROC curves](outputs/figures/three_roc_by_city.png)

Code: `src/experiments_three.py` (training and metrics), `src/figures_three.py` (figures). The twelve-model comparison below is the earlier experiment, kept for reference.
<!-- three-models:end -->

## Earlier experiment: twelve models (held-out test period)

| Model | NYC Acc@1 | NYC Acc@10 | NYC MRR | Tokyo Acc@1 | Tokyo Acc@10 | Tokyo MRR |
|---|---|---|---|---|---|---|
| **GBDT re-ranker (stacked)** | **0.354** | **0.750** | **0.487** | **0.326** | **0.695** | **0.449** |
| Ensemble (LSTM × Bayesian) | 0.310 | 0.717 | 0.443 | 0.286 | 0.653 | 0.405 |
| LSTM | 0.307 | 0.687 | 0.432 | 0.284 | 0.631 | 0.398 |
| Bayesian hierarchical Markov | 0.261 | 0.703 | 0.404 | 0.222 | 0.628 | 0.353 |
| Naive Bayes (context) | 0.237 | 0.575 | 0.346 | 0.203 | 0.569 | 0.322 |
| User frequency | 0.194 | 0.672 | 0.341 | 0.158 | 0.572 | 0.285 |
| Markov-1 (user + global) | 0.205 | 0.514 | 0.308 | 0.219 | 0.530 | 0.323 |
| Markov-2 (back-off) | 0.155 | 0.401 | 0.235 | 0.164 | 0.430 | 0.249 |
| Markov-1 (global) | 0.146 | 0.398 | 0.227 | 0.142 | 0.417 | 0.228 |
| Distance x popularity | 0.058 | 0.272 | 0.119 | 0.081 | 0.269 | 0.139 |
| Popular at this time | 0.009 | 0.047 | 0.021 | 0.033 | 0.136 | 0.064 |
| Most popular | 0.006 | 0.033 | 0.013 | 0.030 | 0.133 | 0.062 |

Acc@K: the true next venue is in the model's top K, ranked against every venue in the city
(5,113 in New York, 7,858 in Tokyo). MRR: mean reciprocal rank (top 20). 17,659 + 64,564
test predictions. Full tables, category-level accuracy, ablations and segments are in `outputs/results/`.

Key findings:

- **Most next stops are revisits** (83.5% in New York, 78.8% in Tokyo). User history is the
  strongest signal; new places are very hard to predict at Acc@1.
- **A copy gate makes the LSTM competitive.** Letting the network add the user's own visit and
  transition counts, gated by context, raised validation MRR from 0.326 to 0.388 in New York.
- **Stacking wins.** The gradient-boosted re-ranker beats every single model in both cities.
- **The Bayesian hierarchy beats per-user and crowd Markov chains** by shrinking sparse users towards
  the crowd. Hyperparameters were chosen by empirical Bayes on the validation period.

### Bangalore

Bangalore is not in TSMC2014. It was cut from the authors' global-scale dataset (April 2012 to September 2013)
with `scripts/extract_city.py` and run through the same pipeline and settings. It is much smaller:
19,141 raw check-ins, and 8,163 check-ins by 156 users at 345 venues
after filtering, giving 572 test predictions. At that size the 95% interval on the best model's
Acc@1 is about ±4 points, so small gaps between models are not meaningful.

| Model | Bangalore Acc@1 | Acc@10 | MRR |
|---|---|---|---|
| **GBDT re-ranker (stacked)** | **0.420** | **0.781** | **0.545** |
| Ensemble (LSTM × Bayesian) | 0.381 | 0.797 | 0.523 |
| LSTM | 0.372 | 0.774 | 0.515 |
| Bayesian hierarchical Markov | 0.348 | 0.783 | 0.496 |
| User frequency | 0.313 | 0.774 | 0.469 |
| Markov-1 (user + global) | 0.257 | 0.514 | 0.350 |
| Naive Bayes (context) | 0.206 | 0.552 | 0.308 |
| Markov-2 (back-off) | 0.142 | 0.304 | 0.192 |
| Markov-1 (global) | 0.140 | 0.304 | 0.190 |
| Distance x popularity | 0.105 | 0.358 | 0.185 |
| Popular at this time | 0.005 | 0.082 | 0.028 |
| Most popular | 0.009 | 0.037 | 0.021 |

The ordering matches the other cities: the re-ranker is best (42.0% Acc@1), and 83.0% of
test next stops are revisits. On this little data the LSTM's validation score peaks after
1 epoch and then falls, so early stopping keeps training short.

## Pipeline

```
raw TSMC2014 ──► dedup (10 min) ──► filter (≥10 check-ins per venue and user) ──► name venues
   ──► trajectories (24 h gap) ──► instances (prev → next) ──► chronological split train | val | test
   ──► generators: Markov, Naive Bayes, hierarchical Bayesian, LSTM (+ copy gate)
   ──► GBDT re-ranker (top-60 candidates × 39 features, trained on val) ──► evaluation ──► web export
```

| Step | Code |
|---|---|
| Download real data (checksums verified) | `scripts/download_data.py` |
| Preprocessing (pandas) | `src/preprocess.py` |
| Spark: Parquet data lake, Spark SQL, MLlib ALS and FP-Growth | `spark/spark_pipeline.py` |
| Count models: popularity, Markov, Naive Bayes, hierarchical Bayesian | `src/models/count_models.py` |
| LSTM with gated copy head, NumPy, hand-written backprop | `src/models/lstm_numpy.py` |
| Two-stage GBDT re-ranker (vectorised features) | `src/models/ranker.py` |
| Tuning, training, evaluation | `src/experiments.py` |
| Figures | `src/figures.py` |
| Export to the website (int8 weights) | `src/export_web.py` |
| Browser inference engine (no dependencies) | `docs/assets/models.js` |
| Python vs browser parity test | `scripts/parity_test.py` |

## Run it

```bash
pip install pandas numpy scipy scikit-learn matplotlib
python scripts/download_data.py      # real Foursquare files, MD5-checked
python run_all.py                    # preprocess, train, evaluate, figures, web export (~1.5 h on 2 CPU cores)
python -m http.server -d docs        # open http://localhost:8000
```

### Adding Bangalore (or another city)

Bangalore is not in the NYC/Tokyo dataset. It is in the authors' global-scale dataset (33M check-ins,
415 cities). Download that zip from the [dataset page](https://sites.google.com/site/yangdingqi/home/foursquare-dataset)
("Global-scale Check-in Dataset", about 775 MB), then:

```bash
python scripts/extract_city.py path/to/the_downloaded.zip   # writes data/raw/dataset_TSMC2014_BLR.txt
python run_all.py                                            # Bangalore now goes through every step
```

The extractor uses only the standard library and reads the zip without unzipping it. Bangalore landmarks and
neighbourhoods are in `src/landmarks.py`; the website picks the city up from `docs/data/cities.json`.

The count models and preprocessing are deterministic. The LSTM's dropout masks are not seeded, so a re-run
gives slightly different LSTM, ensemble and re-ranker numbers.

The Spark job needs `pyspark` and Java; see the Apache Spark section below.

## Apache Spark: the big-data layer

`spark/spark_pipeline.py` runs the whole data side of the project on **Apache Spark 3.5.1 (PySpark)**.
It was run on the real data in local mode on 2 cores (`local[2]`). The same code runs unchanged on a
YARN, Kubernetes or standalone cluster: only `--master` changes.

| Stage | What Spark does | Result |
|---|---|---|
| `ingest` | Reads the raw TSV files (one encoding per city), parses timestamps, writes a **Parquet data lake**, bronze layer partitioned by `city` | 107.8 MB of text → 19.8 MB of Parquet; 820,272 rows |
| `clean` | Dedup with `lag` over a user window, iterative ≥10 filter with `left_semi` joins, trips with a running sum, exact `percentile` time split. Writes silver (clean check-ins) and gold (instances partitioned by `city`, `split`) | **Every count and split date matches the pandas pipeline exactly** for NYC, Tokyo and Bangalore (12 checks per city) |
| `analytics` | Five **Spark SQL** queries over temp views: busiest hours, top categories, trip lengths, revisit share, most common category-to-category moves | `outputs/spark/sql_analytics.json` |
| `models` | Popularity, popularity by time, global Markov-1 as `groupBy().count()` tables; ranks computed with window `rank()` and joins (no example × venue cross join); **MLlib ALS** (implicit feedback) tuned on validation | `outputs/spark/model_metrics.json` |
| `rules` | **MLlib FP-Growth** over the set of venue categories in each trip | `outputs/spark/fpgrowth_rules.json` |

Test results from Spark (Acc@1 / Acc@10 / MRR@20):

| Model | NYC | Tokyo | Bangalore |
|---|---|---|---|
| Most popular | 0.006 / 0.033 / 0.013 | 0.030 / 0.133 / 0.062 | 0.009 / 0.037 / 0.021 |
| Popular at this time | 0.009 / 0.047 / 0.021 | 0.033 / 0.136 / 0.065 | 0.005 / 0.082 / 0.028 |
| Markov-1 (global) | 0.147 / 0.398 / 0.227 | 0.142 / 0.417 / 0.228 | 0.140 / 0.304 / 0.190 |
| ALS, Spark MLlib | 0.086 / 0.511 / 0.210 | 0.064 / 0.445 / 0.171 | 0.233 / 0.626 / 0.355 |

The first three are the same models as in the pandas code, and Spark reproduces their numbers (Markov-1
differs in the 4th decimal because NumPy breaks float32 ties slightly differently). ALS is new: a
matrix-factorisation recommender over user × venue visit counts. It has a strong Acc@10 because it learns
each user's own places, but it ignores the current location, so it stays below the hierarchical Bayesian
model and the GBDT re-ranker. The best ALS rank was the largest one tried (128); bigger ranks move it towards
the "user's own favourites" baseline rather than adding anything new.

FP-Growth finds which kinds of place go together in a trip (minimum support: 1% of trips, and at least 30
trips). Examples: Bus Station ↔ Road (lift 4.3) and {Train Station, Home} → Subway (lift 4.1) in New York,
University ↔ College Academic Building (lift 8.3) in Tokyo, Mall → Multiplex (lift 2.2) in Bangalore.

Honest notes: one machine with 2 cores is not a cluster. On data this size, Spark's fixed overheads
dominate, so 1 core and 2 cores take the same time to clean (about 28 s). Spark earns its keep on the
global dataset (33M check-ins, 2.1 GB), which the same job reads with `--cities` once it is extracted. The
headline models (Bayesian, LSTM, re-ranker) are still trained with the NumPy code.

```bash
pip install pyspark==3.5.1           # needs Java 17 or 21
python spark/spark_pipeline.py       # all stages; or --stages ingest clean analytics models rules
```

## Leakage protocol

- Chronological split: train before 2012-09-05 (NYC), validation until 2012-11-23, test after.
  Tokyo: validation from 2012-11-07, test from 2012-12-10.
- All hyperparameters are tuned on validation. Test is evaluated once, after refitting on train + validation.
- User evidence is online: a prediction at time t sees only that user's check-ins before t.
- The re-ranker is trained on validation-period scores from models fit on train only.

## Website

`docs/` is a static site (GitHub Pages). The map renderer, model inference and charts are plain
JavaScript with no dependencies. Markov, Bayesian, LSTM and ensemble models run live in the browser on
the trip you build. The stacked re-ranker needs the server-side feature pipeline, so the site shows it
on real held-out trips instead. `scripts/parity_test.py` checks that the browser's top-10 lists match
Python's.

Selecting a place shows photos: for landmarks, the Wikipedia article's lead image and summary; for every
place, geotagged Wikimedia Commons photos taken near its coordinates, each credited with author and licence.
They are fetched live from the Wikimedia APIs in the visitor's browser, so nothing is copied into the repo.
The street map uses OpenStreetMap's standard tiles (no API key), with Esri World Street Map as an automatic fallback.

Privacy: home and residential venues are never shown and are removed from displayed predictions.
Replay trips have no user ids or dates. Venue names are inferred from category, neighbourhood and nearby
landmarks, because the raw data has no venue names.

## Data

Dingqi Yang, Daqing Zhang, Vincent W. Zheng, Zhiyong Yu. *Modeling User Activity Preference by
Leveraging User Spatial Temporal Characteristics in LBSNs.* IEEE Trans. on Systems, Man, and
Cybernetics: Systems, 45(1), 129-142, 2015.
[Dataset page](https://sites.google.com/site/yangdingqi/home/foursquare-dataset).
The raw data is not stored in this repo; `scripts/download_data.py` fetches it.

See [INTERVIEW.md](INTERVIEW.md) for a walkthrough of the design decisions.
