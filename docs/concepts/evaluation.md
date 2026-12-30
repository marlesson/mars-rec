# Ranking evaluation

With `ranking_metrics=True` (or `mars-rec evaluate --ranking-metrics`), the test split is evaluated as
a **top-k recommendation** task. Training, `mars-rec evaluate` and
[`inference.run_evaluate`][mars_rec.inference.run_evaluate] all share one implementation,
[`mars_rec.evaluation`](../reference/api/evaluation.md), so their numbers are comparable.

## Protocol

1. **Ground truth.** Only *positive* test rows count: rows whose `output_column` is `> 0` (a
   click, a `label` of 1, a positive rating). Negative rows, such as ratings below the positive
   threshold, are never treated as relevant. When the output column *is* the item (next-item / CE
   models), every row is positive.
2. **Queries.** Positive rows that give the model the same input apart from the item form one
   **query**. The key is the user column plus every other input column, except the item features that
   `candidate_feature_lookup` rewrites per candidate. A collaborative-filtering user with five
   held-out items is one query with five relevant items. A sequential model gets one query per event,
   because each row carries its own history.
3. **Candidates.** Each query is ranked against the **whole catalog**. When the project declares a
   real per-row slate (`available_items_column_name`), the slate is ranked instead. When
   `--prefilter` is set, the project's
   [`CandidateProvider`][mars_rec.filtering.CandidateProvider] pool is ranked. There is no negative
   sampling: metrics computed on a sampled pool (for example 100 random items plus the positive) can
   rank models differently from the exact metrics ([Krichene & Rendle, KDD 2020][sampled]).
4. **Seen items.** Items the user already interacted with in train or validation are removed from
   the candidates. A held-out item that the user also saw in training is removed from the relevant
   set, since it can no longer be recommended. A query left without relevant items is dropped.
5. **Ties** are broken uniformly at random with the run's `seed`. A model that outputs constant scores
   therefore cannot gain hits from the order in which candidates are listed, and re-evaluating a run
   gives identical numbers.
6. **Aggregation.** Each metric is computed per query, averaged within each user, then averaged across
   users. Heavy users do not dominate the result.

`sample_size_eval` caps the number of queries, drawn at random with the run's `seed`. Full-catalog
scoring costs `queries × catalog` forward passes for point-wise models, and the log warns when that
exceeds 50M pairs. The example projects use `sample_size_eval=2000`.

### How candidates are scored

The scores, and so the metrics, are the same on every path. Only the cost differs:

| Model | Path | Cost |
|---|---|---|
| Embedding loss (`infonce`, …) with `get_target_emb` | [`score_candidates_emb`][mars_rec.inference.score_candidates_emb] | One `forward()` per query, then dot products |
| `item_is_input=False` (`ce` / `nll`) | [`score_candidates_ce`][mars_rec.inference.score_candidates_ce] | One `forward()` per query: `[B, n_items]` logits |
| Point-wise with [`encode_query` / `score_matrix`](models.md#factorised-scoring) | [`score_candidates_factorized`][mars_rec.inference.score_candidates_factorized] | `encode_query` once per query, `score_matrix` over the catalogue in item chunks |
| Other point-wise models | [`score_candidates_bce`][mars_rec.inference.score_candidates_bce] | `forward()` on one expanded row per (query, candidate) |

The factorised path is skipped, and the reason logged, when the project rewrites item-dependent
inputs per candidate (`candidate_feature_lookup` / `candidate_feature_fn`) or when
`ranking_scoring="expand"` forces the expanded rows (for debugging). It also serves the per-epoch
validation ranking (`monitor_metric="val_ndcg@10"`) and `mars-rec predict`, which then ranks the whole
catalogue for each input row. On the synthetic matrix factorisation (32 factors, CPU), 2000 queries
× 10,000 items take 2.8 s expanded and 0.05 s factorised.

## Metrics

All metrics are reported at every cut-off of `ranking_ks`, `k ∈ {5, 10, 20}` by default. Set
`ranking_ks = [1, 5, 10]` when the top slot matters, for example re-ranking logged impression slates
of ~20 items, where `hit_rate@10` is nearly saturated and `hit_rate@1` / `exposure_tv@1` are what
counts. The group exposure metrics, the per-epoch `val_<metric>@k` and the reranker grids use the
same cut-offs, and a `monitor_metric` / `monitor_constraint` at a `k` outside them fails at start-up.
`ranking_exposure_k` is the exposure cut-off given to rerankers (`RerankContext.exposure_k`, also the
`k` of `group_exposure.png`); unset, it is the smallest `k ≥ 10`, else the largest. To evaluate a
trained run at other cut-offs without retraining, use
`mars-rec evaluate --task-id <ID> --ks 1,5,10 [--exposure-k 1] [--reranker-grid grid.toml]`; the
cut-offs used are recorded in the protocol (`ks`, `exposure_k`). For a query, `R` is its relevant set and `hits` are
the relevant items in its top-k.

| Metric | Definition |
|---|---|
| `hit_rate@k` | 1 when at least one relevant item is in the top-k |
| `precision@k` | `|hits| / k` |
| `recall@k` | `|hits| / |R|` |
| `ndcg@k` | DCG with binary relevance divided by the ideal DCG of `min(|R|, k)` hits |
| `mrr@k` | `1 / rank` of the first relevant item (0 when there is none in the top-k) |
| `map@k` | Average precision truncated at k: `Σ precision@i · rel_i / min(|R|, k)` |
| `coverage@k` | Share of the catalog that appears in at least one top-k list |
| `gini@k` | Gini index of how often each catalog item is recommended (0 = even exposure, 1 = a single item gets every slot) |
| `avg_popularity@k` | Mean training popularity of the recommended items, measured as users with a positive interaction (ARP) |
| `novelty@k` | Mean self-information `-log2(popularity / n_users)` of the recommended items. Higher means less popular items |

With one relevant item per query, `recall@k == hit_rate@k` and `map@k == mrr@k`. These metrics
differ only when queries have several relevant items.

The accuracy metrics measure whether the model finds what the user consumed. The beyond-accuracy
metrics measure whether it recommends the same few popular items to everyone, which accuracy alone
hides ([Kaminskas & Bridge, 2016][beyond]).

## Popularity baseline

The evaluation also ranks the same queries and candidates by training popularity, with the same
seen-item exclusion. A model that does not beat this most-popular baseline has not learned
personalisation. The training log prints the model and baseline side by side:

```text
  metric                    model popularity
  ndcg@10                  0.3674     0.3976
  coverage@10              0.4539     0.4478
```

## Item-group exposure

With `ranking_item_group_column` set, the test evaluation also measures how the recommendations'
exposure is shared among **item groups**: genres, providers, upload types, popularity tiers, or any
other column of the splits. The metrics are computed from the same top-k lists, for the model and
for the popularity baseline, by
[`compute_group_exposure_metrics`][mars_rec.evaluation.compute_group_exposure_metrics]:

```bash
mars-rec run supervised ... --ranking-metrics --ranking-item-group-column genre --ranking-group-target catalog
mars-rec results --metric exposure_tv@10 --metric reo@10
```

**Groups and target.** Each item's group is its value in the column. The value is read from the
train, validation and test CSVs and then the project's metadata CSV, and the first non-empty value of
an item wins. A list value (or a string holding a Python list, as a CSV stores it) puts the item in
several groups, and it then counts for each of them. Items without a value belong to no group and are
left out of the shares. The group-aware rerankers read and parse the column the same way
([`ItemGroups.from_values`][mars_rec.evaluation.ItemGroups.from_values]). The target
`w` is set by `ranking_group_target`:

- `uniform`: equal shares.
- `catalog`: each group's share of the catalogue.
- explicit JSON weights, normalised to sum to 1.

**Exposure shares** are pooled over every list. With `x_g` the share of group `g`, which counts each
rank once, or `1/log2(rank+1)` with `ranking_group_position_weight=dcg`:

| Metric | Definition |
|---|---|
| `group_share_<g>@k` | `x_g` |
| `exposure_tv@k` | total variation `½ Σ_g ∣x_g − w_g∣` (0 = on target) |
| `exposure_kl@k` | `KL(w ‖ x)` in nats |
| `exposure_js@k` | Jensen–Shannon divergence of `x` and `w`, base 2 (0 to 1) |
| `min_share_ratio@k` | `min_g x_g / w_g` over groups with a positive target (1 = every group reaches its target) |

**Per list** (Geyik et al., KDD 2019). These are averaged per user and then over users, like the
accuracy metrics:

| Metric | Definition |
|---|---|
| `ndkl@k` | `Σ_{i≤k} KL(p_i ‖ w) / log2(i+1)` divided by `Σ_{i≤k} 1/log2(i+1)`, with `p_i` the group shares of the list's top-i |
| `min_skew@k`, `max_skew@k` | `min_g` / `max_g` of `log(p_g / w_g)` over the top-k, for groups with a positive target |

**Recommendation rates** (Zhu et al., SIGIR 2020). These count every (list, item, group)
membership:

| Metric | Definition |
|---|---|
| `rsp@k` | ranking statistical parity: std / mean over groups of `P(rec@k ∣ g)`, the group's recommended items over its candidate items (seen items excluded) |
| `reo@k` | ranking equal opportunity: std / mean over groups of `P(rec@k ∣ g, relevant)` |
| `recall_g<g>@k`, `recall_min@k` | that per-group recall and its minimum |

Lower is fairer for TV, KL, JS, NDKL, RSP and REO. Some edge cases:

- An empty share inside a logarithm (KL, NDKL, skew) is smoothed to `1e-6`. As a result, `min_skew` is
  very negative whenever a list misses a group with a positive target.
- Groups without candidates are left out of RSP. Groups without relevant items are left out of REO,
  and their `recall_g` is `nan`.
- A metric with nothing to average is `nan`.

The pooled, rank-uniform shares are the same exposure counts as FairDiverse's `Exposure` mode. TV,
KL, JS, RSP, REO, NDKL and skew follow the papers above. `group_exposure.png` plots the shares against
the target. These metrics describe the item side (providers); user-side fairness and re-ranking for
exposure are out of scope here.

## Confidence intervals

A difference of a few percent between the model and the baseline can be noise. The test evaluation
therefore adds a 95% interval to every per-user metric (accuracy metrics, `avg_popularity`,
`novelty`) with [`paired_bootstrap_ci`][mars_rec.evaluation.paired_bootstrap_ci]: 1000 resamples of
the evaluated **users** with replacement, the same users for the model and the baseline. Because the
resamples are paired, the interval of the difference removes what both share (some users are easy
for every ranker) and is much narrower than the two intervals side by side suggest. When it
excludes 0, the difference holds across users; when it does not, the run cannot tell the two apart.
`coverage` and `gini` describe the whole set of lists rather than a user and get no interval.

```json
"ndcg@10": {
  "model": [0.314, 0.426],
  "baseline": [0.347, 0.451],
  "difference": [-0.054, -0.004],
  "relative_difference": [-0.139, -0.011]
}
```

The bootstrap draws from its own generator (seeded with the run's `seed`), so it changes neither the
ranking nor the metrics. The intervals reflect the users of this test split; differences between
training seeds are a separate source of variance (see `mars-rec results --group-seeds`).

## Comparing runs: paired significance tests

The intervals above compare a run with the popularity baseline. To compare two **runs** (two
models, two settings), use `mars-rec compare`. With `ranking_metrics=True` the test evaluation also
writes `eval/test/per_query.parquet`: one row per ranked query, with the user, the query (its row in
the test frame), its relevant items and `ndcg`, `hit_rate`, `recall`, `precision`, `mrr` and `map`
at every k. Averaging a column per user, then over users, gives the reported metric.

```bash
mars-rec compare --task-ids <A>,<B> --metric ndcg@10 --metric recall@20
mars-rec compare --task-ids <A>,<B>,<C> --test permutation --holm
```

Two runs of the synthetic example, `n_factors` 2 (A) vs 16 (B):

```
476 queries, 476 users; paired by user (bootstrap, 10000 resamples, seed 0); difference = B - A
    metric           A           B mean A mean B   B - A    rel             95% CI         p p (Holm)
   ndcg@10 …97b871b6ca …fece62a00f 0.1888 0.3053 +0.1165 +61.7% [+0.0906, +0.1429] 9.999e-05   0.0002
 recall@20 …97b871b6ca …fece62a00f 0.4180 0.5627 +0.1447 +34.6% [+0.1109, +0.1774] 9.999e-05   0.0002
```

The smallest bootstrap p-value is `1 / (resamples + 1)`. Raise `--n-resamples` to resolve smaller
ones.

How it works ([`mars_rec.stats`][mars_rec.stats]):

1. The runs' query sets must match: same users, query rows and relevant items. Runs evaluated on
   different splits, or with a `sample_size_eval` that sampled different queries, are refused.
   `--intersect` compares them on the queries they share.
2. Each run is averaged per user (`--by user`, the default, the same aggregation as the reported
   metrics). `--by query` pairs the raw queries instead.
3. For every pair `(A, B)` in the order given, the per-user differences `B - A` are tested:
   - `--test bootstrap` (default): users resampled with replacement. It gives the percentile interval
     and the two-sided p-value of the distribution shifted to the null.
   - `--test permutation`: a sign-flip randomisation test. It is exact over all `2^n` sign assignments
     for up to 16 users, and Monte Carlo above that.

   The interval is always the paired bootstrap one.
4. `--holm` adds Holm-Bonferroni adjusted p-values over every pair and metric.

Results depend only on `--seed` (default 0), and `--json` prints them for scripts. A paired test on
the same queries is far more sensitive than comparing seed means (`results --group-seeds`). It tests
these models on this test split; it does not cover the variance between training seeds. To cover
that, compare several seeds of each configuration.

### Pooling seeds

With several seeds per configuration, one test per seed pair splits a small, consistent effect into
several underpowered tests ("significant in 2 of 5 seeds"). Pool them into one test instead:

```bash
# explicit groups: one unit per seed, ';'-joined, paired by position
mars-rec compare --units "<A42>;<A7>;<A13>,<B42>;<B7>;<B13>" --metric hit_rate@1
# every finished seed of each run's configuration, paired by seed
mars-rec compare --task-ids <A42>,<B42> --group-seeds --metric hit_rate@1
mars-rec compare --units "run:a.toml:grid/fairco__lam=0.1,run:b.toml" --group-seeds
```

1. Each seed pair is aligned as above (same queries within the pair; `--intersect` applies per pair).
   Different seeds may evaluate different queries.
2. In each pair, the units are users (or queries with `--by query`). A unit's values are averaged
   over the seeds that evaluate it, so its mean `B - A` is the mean of its per-seed differences.
3. One paired test (the same bootstrap or permutation) runs on these pooled values. `--holm` counts
   one test per pooled pair and metric.

`--group-seeds` expands a run to the finished runs with the same configuration (the key of
`results --group-seeds`: parameters equal up to `seed`). A seed that only one side has is dropped
with a warning. In a `;` group, the i-th units of the groups are paired; a warning names positions
whose `seed` differs. The output adds the per-seed mean differences (`per seed B - A`, and
`per_seed_difference` / `n_seeds` in `--json`).

The interval covers the sampling of users **for this set of seeds**. It does not measure how much
the difference would move with other training seeds. Read the per-seed differences next to it:
a pooled p below 0.05 with seeds of both signs is a weaker claim than five positive seeds.

### Comparing at the same constraint level

To claim that a method beats a post-processing baseline (FairCo, a controller, MMR, ...), compare
them **at the same fairness level**. The baseline has a strength knob, and its accuracy depends on
how hard it pushes. A fixed baseline configuration mixes the effect of the method with the effect of
the fairness level. The matched mode chooses the baseline's configuration at the target's level, on
validation:

```bash
mars-rec compare --target <RUN> --against <BASE_RUN>:rerank-grid \
    --match 'exposure_tv@1<=target' --objective hit_rate@1:max --metric hit_rate@1 [--group-seeds]
```

1. `--against <run>:<grid>[/<family>]` names a reranker grid of a run
   (`mars-rec evaluate --reranker-grid`). Each family is matched separately (`identity` excluded),
   or only the family given.
2. `--match` reads the target's value of each metric on `--select-on` (val). `target` stands for that
   value; a number can be given instead. Several clauses are comma-separated.
3. Per family, the configuration with the best `--objective` among those meeting every clause on
   validation is chosen. Ties keep the configuration listed first in the grid.
4. The chosen configuration (A) and the target (B) are tested on test with the paired test above.
   The output shows the matched metric's validation and test values on both sides, so you can see
   whether the match held on test. A family without a feasible configuration is reported as
   `infeasible`.
5. With `--group-seeds`, one configuration is chosen per seed and the test is pooled over the seeds.

**Where the target's validation value comes from.** The grid's validation metrics are computed on
`sample_size_eval` validation queries. A run's kept-epoch metrics use `val_ranking_sample_size`
queries instead, and with a small margin the difference between the two samples can decide which
configurations pass. The target's value is therefore read, in order, from:

- the target's own grid configuration (when `--target` is `<run>:<grid>/<config>`);
- the `identity` row of the target's grid with the same name as the baseline's, which uses the same
  protocol and queries;
- `eval/val`;
- the kept epoch's `val_<m>`.

The output names the source and warns when it is not a grid. To match on the same queries, run
`mars-rec evaluate --task-id <RUN> --reranker-grid grid.toml --name rerank-grid` on the target as
well: any grid, even one with only `identity`.

## ROC-AUC

With `ranking_metrics=True` the test rows (positives and negatives) are also scored for ROC-AUC by
[`compute_roc_auc`][mars_rec.evaluation.compute_roc_auc]. It reports binary `roc_auc` for one score per
row and macro one-vs-rest `roc_auc_ovr` for `[N, C]` logits. ROC-AUC depends only on the order of the
scores, so binary scores are used exactly as the model returns them, whatever the loss. No sigmoid or
clipping is applied, either of which would turn distinct scores into ties.

## Where the results go

| File | Keys |
|---|---|
| `metadata.json`, `eval/<name>/metrics.json` | `ranking_metrics` (model), `ranking_baseline` (most popular), `ranking_protocol`, `roc_auc_metrics` |
| `eval/<name>/metrics.json` | `ranking_confidence_intervals` (see above), `classification_threshold` |
| `eval/<name>/predictions.csv` | One row per query: user, `relevant_items`, `sorted_actions` (top-20 items), `action_scores`, `n_candidates` |
| `eval/<name>/per_query.parquet` | One row per query: `user`, `query`, `relevant` and the per-query accuracy metrics, for `mars-rec compare` |

`ranking_protocol` records how the numbers were produced. It holds the candidate source
(`full_catalog`, `available_items` or the provider name), whether seen items were excluded, the
number of test rows, positive rows, queries, users and relevant items, how many relevant items were
dropped as already seen, the average number of candidates and the catalog size. Compare runs only
when their protocols match.

[`inference.run_evaluate`][mars_rec.inference.run_evaluate] works from a task directory alone, with
no training data. It therefore does not exclude seen items and computes neither the popularity
metrics nor the baseline. Use `mars-rec evaluate` for the full protocol.

## Training-time metrics

The `metrics` list used during training (`ndcg@10`, `top_10_accuracy`, … from
[`METRIC_REGISTRY`][mars_rec.torch.metrics]) is computed per batch on the validation split, for
monitoring and early stopping. It is a different measurement from the offline ranking evaluation
above and is not comparable to it.

## Selecting epochs by ranking quality

By default the best epoch (the checkpoint that is kept) and early stopping follow `val_loss`. With
sampled negatives, `val_loss` scores "positive vs. sampled or explicit negative" row by row. It can
disagree with ranking quality, so the run may keep the wrong epoch.

Monitor a ranking metric of the validation split instead:

```bash
mars-rec run supervised ... --monitor-metric val_ndcg@10 --monitor-mode max
```

Any metric above works with the `val_` prefix (`val_recall@20`, `val_coverage@10`, ...). Every epoch,
the validation split is ranked with this page's protocol, using the current model and
`val_ranking_sample_size` queries (default 2000). The seen items to exclude are the training interactions.
Every metric is logged to `history.csv` as `val_<name>`. The queries and candidates are built once, and
the evaluation restores every random generator, so training itself is unchanged. Higher-is-better
metrics require `--monitor-mode max`; the default `min` would keep the worst epoch and is rejected.

### Exposure metrics per epoch

With `ranking_item_group_column` set, the validation split is ranked every epoch even when
`val_loss` is monitored, and every [item-group exposure](#item-group-exposure) metric is logged as
`val_<name>` (`val_exposure_tv@10`, `val_group_share_<group>@10`, ...). The fairness / relevance
trade-off can then be followed epoch by epoch in `history.csv`. These metrics can be monitored too:
lower-is-better ones (`exposure_tv/kl/js`, `ndkl`, `max_skew`, `rsp`, `reo`) need
`--monitor-mode min`, and higher-is-better ones (`min_share_ratio`, `min_skew`, `recall_min`) need
`max`.

### Constrained epoch selection

Selecting by relevance alone keeps the least fair epoch of a model that trades relevance for
exposure. `monitor_constraint` keeps the best `monitor_metric` **among the epochs that satisfy every
clause**:

```bash
mars-rec run supervised ... --ranking-item-group-column provider \
  --monitor-metric val_ndcg@10 --monitor-mode max \
  --monitor-constraint "val_exposure_tv@10<=0.1,val_coverage@10>=0.4"
```

- A clause is `<metric><op><value>`, with `op` one of `<=`, `>=`, `<`, `>`, on any logged metric
  (`val_loss`, ranking, exposure and Lightning metrics). A metric the run does not log fails at the
  end of the first epoch, listing the logged ones.
- The checkpoint and early stopping follow the constrained score
  ([`mars_rec.selection`](../reference/api/selection.md)). A feasible epoch always beats an infeasible
  one. When no epoch is feasible, the epoch with the smallest total relative violation is kept and a
  warning is logged. On ties, the first epoch wins.
- `metadata.json` records `history.constraint` and `history.best_epoch_feasible`. `history.best_epoch`,
  `training/plot_history.png` (dotted bound lines) and `mars-rec results` all use the same rule.
- The parameter is left out of the `task_id` while it is empty.

## Trade-off reporting across runs

With exposure or diversity metrics, comparing methods means comparing **trade-offs**. Typical
questions are "which method has the best NDCG@10 at exposure TV ≤ 0.1?" and "which runs does no
other run beat on both NDCG@10 and TV?". `mars-rec results` answers both from the existing
artifacts, without re-running anything.

The choice is made on the **validation** split and the chosen runs are reported on **test**.
Choosing on test numbers overfits the test split. The validation values are the per-epoch
`val_<metric>` of the kept epoch: train with a `val_<metric>` monitor, a `monitor_constraint` or a
`ranking_item_group_column`, so the validation split is ranked every epoch. If an
`eval/val/metrics.json` exists, its `ranking_metrics` are used as a fallback. Runs without
validation values are left out, with a note. `--select-on test` is allowed, but it is labelled as
optimistic in the output.

**Budgets.** For each group, the run with the best `--objective` among the runs that meet each bound
on validation:

```bash
mars-rec results --project fair --budget 'exposure_tv@10<=0.2,0.1,0.05' \
  --objective ndcg@10:max --group-by recommender_module_class
```

```
Best ndcg@10 (max) per group under exposure_tv@10 budgets, chosen on val; cells: test ndcg@10 (test exposure_tv@10). — = no run meets the budget on val.
                                <=0.2                           <=0.1                          <=0.05
group
Base                                —                               —                               —
Fair   0.2800 (exposure_tv@10 0.1600)  0.2900 (exposure_tv@10 0.1200)  0.2600 (exposure_tv@10 0.0400)
MMR    0.2700 (exposure_tv@10 0.0800)                               —                               —
```

Each cell holds the chosen run's **test** objective and its **test** constraint value. A run chosen
on validation can break the bound on test, as `Fair` does at `<=0.1` above, and the cell shows that
as is. A budget that no run meets on validation is `—`; it is never relaxed. The table is followed by
the chosen task ids.

**Pareto front.** The runs that no other run beats on every objective, on the validation split,
sorted by the first objective:

```bash
mars-rec results --pareto ndcg@10:max,exposure_tv@10:min --plot pareto.png
```

`--plot` draws the first two objectives: every run coloured by its group, with the front ringed and
joined.

Options shared by both reports:

- `--group-by KEY` makes one selection per group. `KEY` is a params key, also looked up inside
  `recommender_extra_params`. Alternatively `re:<pattern>` is matched on the run label
  `<model class> <extra params as JSON>`, and the group is the first capture group (or the whole
  match). The default groups by model class.
- `--group-seeds` averages runs that differ only in `seed` before choosing. Cells then show
  `mean ± std` over the seeds.
- The functions are in [`mars_rec.tradeoff`][mars_rec.tradeoff].

**Trained runs and post-processing in one table.** In fairness or diversity studies, the candidates
are usually a mix of two kinds:

- trained models: one run per trade-off value (regularisers, fair negative sampling, ...);
- re-rankings of a base model: one configuration per trade-off value, from
  `mars-rec evaluate --reranker-grid` ([grids](reranking.md#grids-and-validation-based-selection)).

`--include-rerank-grids [NAME]` adds every configuration of the listed runs' grids (or only of the
grid `NAME`) as a candidate:

```bash
mars-rec results --budget 'exposure_tv@10<=0.1,0.05' --objective ndcg@10:max --include-rerank-grids
```

- A configuration is labelled `<run>/<grid>/<config>` and grouped as `<run group>/<grid family>`
  (for example `NCF/fair`). Each post-processing family therefore gets its own selection on
  validation, next to the trained groups.
- Its validation and test values come from the grid's `summary.csv`.
- The grid's `identity` configuration is the run itself and is not repeated, unless
  `--include-identity` (below).
- With `--group-seeds`, the same configuration of runs that differ only in `seed` is averaged.
- The grid's validation metrics are computed on `sample_size_eval` validation queries, while the
  runs' come from the kept epoch (`val_ranking_sample_size` queries). Both use the same protocol,
  but the query samples can differ, and the report says so.

**A leaderboard of methods.** To ask "what is the best FairCo, on any base model?", group the grid
configurations by family alone with `--grid-group family`:

```bash
mars-rec results --budget 'exposure_tv@10<=0.1' --objective ndcg@10:max \
    --include-rerank-grids --grid-group family --family-map 'fairco_mix.*=FairCo (mix),mmr.*=MMR'
```

- Every configuration of family `fair` is a candidate of the group `fair`, whatever its base run.
  Run rows (the model's own score) keep their `--group-by` group.
- `--family-map 'regex=label,...'` renames groups (grid families or run groups): the first pattern
  that matches the **whole** name wins, and groups that get the same label are selected together.
  A pattern that matches no group is reported. Patterns cannot contain `,`; the label follows the
  last `=`.
- `Chosen runs` ranks the feasible groups of each budget by their test objective and names the
  chosen candidate's base run and configuration (`(model score)` for a run row). The choice itself
  is made on `--select-on`.
- A group with more candidates (the same family on 2–3 bases) picks the best of more validation
  values, which makes its validation value more optimistic. The test values of the chosen
  candidates stay unbiased.

**Ranking a run through its grid's identity row.** With `--include-identity`, a run whose grid has
an `identity` row (the model's own ranking, no reranker) is a candidate through that row instead
of its run row:

```bash
mars-rec results --budget 'exposure_tv@1<=0.2' --objective hit_rate@1:max \
    --include-rerank-grids --include-identity
```

- The validation values then come from the same queries as the other grid configurations, so the
  plain model and the re-rankings are compared on equal terms.
- The grid's cut-offs count. A run trained with `ranking_ks=[5,10,20]` and evaluated with
  `mars-rec evaluate --reranker-grid grid.toml --ks 1,5,10 --exposure-k 1` has no `val_hit_rate@1`
  on its run row and is left out without the flag; its identity row has it.
- The identity row stays in the run's own group (`<run group>`, also with `--grid-group family`) and
  shows `<grid>/identity` as its configuration. With several grids, there is one identity row per
  grid; the run row is dropped as soon as one exists, and the report counts the replaced runs.
- Runs without a grid keep their run row. With `--group-seeds`, a configuration whose seeds mix
  the two sources is not merged and the report warns.

To test a trained run against a grid configuration of another run on the same test queries, use
`mars-rec compare --units`:

```bash
mars-rec compare --units <FAIR_RUN>,<BASE_RUN>:rerank-grid/fair__strength=3 --metric ndcg@10
```

A unit is either a run (`<task_id>`, read from `--eval`) or a grid configuration
(`<task_id>:<grid>/<config>`, on `--grid-split`). Units evaluated on different queries are
refused, as for runs.

[sampled]: https://research.google/pubs/on-sampled-metrics-for-item-recommendation/
[beyond]: https://research.ucc.ie/en/publications/diversity-serendipity-novelty-and-coverage-a-survey-and-empirical/
