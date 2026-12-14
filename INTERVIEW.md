# Interview guide: Next Stop (next-location prediction)

How to present this project in 2 minutes, then how to answer the follow-up questions.
All numbers are from `outputs/results/` (test period, never used for tuning).

## The 30-second version

> "I built a next-location recommender on the real Foursquare check-in dataset: 801k check-ins
> from New York and Tokyo. Given someone's recent check-ins, it ranks every venue in the city by how
> likely it is to be their next stop. I compared twelve models, from popularity baselines through
> Markov chains and a hierarchical Bayesian model to an LSTM I wrote from scratch in NumPy, and a
> two-stage gradient-boosted re-ranker that stacks them. The re-ranker gets the exact venue first
> 35.4% of the time in New York and 32.6% in Tokyo, against 14.6% and 14.2% for a
> Markov chain. I deployed the models to a static website where they run in the browser."

## The 2-minute walkthrough (follow the pipeline)

1. **Data.** Foursquare TSMC2014: 227k NYC and 574k Tokyo check-ins, April 2012 to February 2013.
   Eight columns: user, venue, category, latitude, longitude, timezone offset, UTC time.
2. **Cleaning.** Merge repeat check-ins within 10 minutes, then drop venues and users with fewer
   than 10 check-ins (iterated until stable). That's the standard next-POI preprocessing.
   Result: 5,113 venues in New York and 7,858 in Tokyo.
3. **Trajectories.** Cut each user's history at gaps over 24 hours. Each consecutive pair inside a
   trajectory is one prediction instance.
4. **Split by time, not at random.** Train, then validation (tuning and stacking), then the last
   20% of time as test. A random split leaks the future into training.
5. **Models**, each adding one kind of information (see below).
6. **Evaluation.** Rank all venues in the city. Report Acc@1/5/10, MRR, NDCG@10, at venue and at
   category level, plus breakdowns: revisits vs new places, new users, hour of day.
7. **Deployment.** The models are exported to about 2 MB of int8 weights and run in JavaScript.
   A parity test checks that the browser gives the same top-10 lists as Python.

## The models, and why each one exists

| Model | What it adds | Key idea to say |
|---|---|---|
| Popularity, popularity by time | Nothing personal | The floor: about 1% Acc@1 with thousands of venues |
| User frequency | The person's own habits | Most next stops are revisits (83.5% in NYC test) |
| Markov-1 / Markov-2 | Sequence: where people go after place A | Transition matrix = a `groupBy(prev, next).count()` in Spark |
| Naive Bayes | Context: hour, weekday, user | Conditional independence; fast, surprisingly strong |
| Hierarchical Bayesian Markov | Smoothing across levels | Dirichlet priors nest: time-of-day popularity → crowd transitions → user profile → user transitions. Sparse users fall back to the crowd. Hyperparameters by empirical Bayes (grid search on validation likelihood/MRR). Time decay on user counts. |
| LSTM with copy gate | Long sequences + learned representations | Written in NumPy with hand-derived BPTT (gradient-checked). The **copy gate** is the key: the output adds `gate(context) × history features`, so the model learns when someone returns to a known place and when they explore. It raised validation MRR from 0.326 to 0.388 in NYC. |
| Ensemble LSTM × Bayes | Two different error patterns | Log-linear mix, weight tuned on validation |
| GBDT re-ranker | Everything, combined non-linearly | Industry two-stage recommender: candidate generation (top 60 from four models) + learning to rank with 39 features. Trained on the validation period only, so the stacking can't leak. |

## Results to remember

| | New York | Tokyo |
|---|---|---|
| Venues to choose from | 5,113 | 7,858 |
| Test predictions | 17,659 | 64,564 |
| Markov-1 Acc@1 | 14.6% | 14.2% |
| Bayesian Acc@1 | 26.1% | 22.2% |
| LSTM Acc@1 | 30.7% | 28.4% |
| **Re-ranker Acc@1 / Acc@10** | **35.4% / 75.0%** | **32.6% / 69.5%** |
| Revisit share of test | 83.5% | 78.8% |
| Re-ranker Acc@1 on revisits / new places | 42.3% / 0.5% | 40.8% / 2.2% |

For context, published next-POI papers report Acc@1 around 0.2-0.3 on these two cities (for example
GETNext and STHGCN). Their protocols differ: they predict only certain steps and handle users and
history differently. So say "in the same range", never "better than".

## Likely questions and good answers

**Why is this a big-data problem?** Volume (the global version is 33M check-ins in 415 cities),
sparsity (long-tailed users and venues), and every model's statistics are counts that parallelise.
`spark/spark_pipeline.py` runs the data side on Apache Spark 3.5.1: a Parquet data lake
(bronze → silver → gold), cleaning with window functions (`lag` for dedup and trips) and
`left_semi` joins, an exact `percentile` time split, Spark SQL analytics, count models as
`groupBy().count()`, MLlib ALS and FP-Growth. Every cleaned count and split date matches the
pandas pipeline exactly. Be precise about scale: it ran in local mode on 2 cores, which is the same
code a cluster runs but not a cluster. The headline models are still the NumPy ones.

**What did Spark add beyond pandas?** Two MLlib models. ALS (implicit-feedback matrix
factorisation) gets Acc@10 0.51 in NYC because it learns each user's places, but it ignores where
the user is now, so it stays below the Bayesian model. FP-Growth mines trips for categories that
go together, e.g. Bus Station ↔ Road (lift 4.3) in NYC and Mall → Multiplex in Bangalore.

**Did more cores make it faster?** No: 1 and 2 cores both clean the data in about 28 s. With
800k rows, Spark's start-up and shuffle overheads dominate. It pays off on the 33M-row global
file, which the same job handles by adding cities.

**Why not a random train/test split?** Check-ins are a time series. A random split lets the model
see a user's future visits, which inflates accuracy and doesn't match deployment.

**How do you avoid leakage in stacking?** The base models are fit on train and score the
validation period. The re-ranker learns from those validation scores. For test, the base models are
refit on train + validation and the frozen re-ranker scores test. User history is always "online":
only check-ins strictly before the prediction time.

**Why does the Bayesian model beat the Markov chain so clearly?** Markov from the crowd ignores who
you are, and per-user Markov is too sparse. The hierarchy shrinks each user's estimates towards
the crowd in proportion to how much evidence they have. That is exactly what Dirichlet priors do:
the posterior mean is (counts + α·prior) / (total + α).

**Why did the plain LSTM underperform at first?** About 80% of next check-ins are revisits, and a
softmax over thousands of venues has to memorise each user's places in its weights. The copy gate
gives it direct access to the user's history (the pointer-network idea from DeepMove and LSTPM).

**What does the re-ranker rely on most?** See `ranker_ablation.csv`: dropping user-history
features or venue/distance/time features hurts most; the LSTM features add a smaller but real gain.

**Where does it fail?** New places. Accuracy on venues the user has never visited is close to zero
at Acc@1, because nothing in their history points there. Category-level prediction is much easier
(44.2% Acc@1 in NYC), which is why a product would combine the two.

**How would you improve it?** Graph models of the venue transition network (GNNs, like GETNext),
time-aware attention instead of an LSTM, per-segment hyperparameters, and running the Spark job on the
global dataset on a real cluster. Also a calibrated "explore" model for new places.

**Privacy?** Check-ins reveal homes and routines. The site never shows home or residential
locations and strips them from predictions. Replay trips have no user ids or dates. Venue names
are inferred from category, neighbourhood and nearby landmarks (the raw data has no names).

**What did you write yourself vs use a library for?** The LSTM (forward pass, backprop, Adam,
dropout, weight decay, early stopping), the Markov and Bayesian models, the vectorised feature
pipeline, the evaluation, the in-browser inference engine and the map renderer. scikit-learn
provides the gradient-boosted trees; pandas and NumPy the data handling.

## Demo script (60 seconds)

1. Open the site. Times Square is already in the trip. Point at the predictions: staying at
   Times Square, nearby hotels and subway stations, Bryant Park, Rockefeller Center.
2. Click Bryant Park in the list. The trip line grows and the predictions update.
3. Switch the model tabs: Markov only looks at the last stop, the LSTM uses the whole trip.
4. Change "Next check-in" to 4 hours, or the start time to 20:00: predictions shift towards
   restaurants and bars.
5. Switch to Tokyo and start at Shinjuku Station.
6. Scroll to "Real trips" to show held-out trips with right and wrong predictions.
