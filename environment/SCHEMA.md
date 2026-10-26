# Domain Metric Mining: authoritative contract

Every numerical convention and every graded JSON key is specified here. `problem.json` is synthetic; record IDs identify different retrieval items, not people. There is no external data or internet dependency. Read `/app/data/problem.json` and construct a single Python program at `/app/output/engine.py`. NumPy 2.3.2 and SciPy 1.16.1 are installed. The grader runs the submitted program as UID/GID 10001 from a foreign working directory with no usable `PYTHONPATH`, with 1 GiB address-space, 64-process and 16 MiB output limits. Do not import sibling files under `/app/output`. One stdin line contains one JSON request. Write exactly one JSON object to stdout and exit 0. Default top-level request is `{"op":"run"}`; if `problem` is omitted, load `/app/data/problem.json`. Hidden requests supply `problem` inline and change the shape and encodings.

## Input object and coordinate systems

`problem` is an object with exactly these semantic fields:

- `version`: integer 1; `config`: the configuration object described below.
- `domains`: array of `{id, manifest, landmarks}`. `manifest` has `columns` (a length-d integer permutation of `[0,...,d-1]`), `scale` and `offset` (length-d numeric vectors). Each `landmarks` row has `wire` and `reference`, each a length-d numeric list. `wire` is encoded using that domain's manifest; `reference` is already in common coordinates. Domain array order is not semantically meaningful.
- `train`: array of `{id,domain,label,embedding,positive_id,negative_ids}`. The positive ID identifies a gallery item of the same class; `negative_ids` identify candidate gallery items of other classes. Every negative candidate is assigned the domain of its gallery record. IDs are unique globally within each record collection. There is at least one negative candidate per domain for each anchor.
- `gallery`: array of `{id,domain,label,embedding}`. `calibration` uses that same structure, with known correct class labels. `queries` uses the same structure but its `label` is not used for scoring or calibration and may be absent on unseen requests. There is at least one gallery member of every calibration class.

For a record or landmark's encoded length-d vector `v`, first recover the domain's *wire-coordinate* vector with `x[j] = v[manifest.columns[j]] * manifest.scale[j] + manifest.offset[j]`. All records and landmarks are decoded this way. The domains' wire frames then require alignment to the supplied common-coordinate landmark references.

`config` fields, all required: `dim`, `classes`, `landmark_huber`, `alignment_rounds`, `mining_rounds`, `gradient_steps`, `step_size`, `trace_cap`, `ridge`, `margin`, `alpha`, `top_k`, `rho_by_domain` (mapping every domain ID to a nonnegative float). There are no hidden defaults inside `config`.

## Coordinate alignment

For each domain separately, decode all landmarks to form rows of matrices X (wire) and Y (reference), preserving landmark row order. Start weights `w_i=1`. Repeat exactly `alignment_rounds` times:

1. Form the weighted means `a=sum_i(w_i X_i)/sum_i(w_i)`, `b=sum_i(w_i Y_i)/sum_i(w_i)` and weighted cross-covariance `C=(X-a)^T diag(w)(Y-b)`.
2. Take any full SVD `C=U S V^T`. Define the orthogonal map `R=U V^T`; reflections are permitted. Define the row-vector shift `t=b-a R`. Mapped common coordinates for any decoded wire vector x are `x R+t`.
3. Compute each landmark residual norm `e_i=||X_i R+t-Y_i||_2` and set the next weight `w_i=min(1,landmark_huber/max(e_i,1e-12))`.

Use the map from the **last** round (do not perform an extra update after it). `landmark_rmse=sqrt(mean_i ||X_i R+t-Y_i||_2^2)` is *unweighted*, including the supplied outliers. Output aligned records in the shared frame. Orthogonal matrix elements and RMSE are compared with floating-point tolerances, not bytewise.

## Metric training with changing mined negatives

For two aligned row vectors x and y, define `d_M(x,y)=(x-y)^T M(x-y)` for symmetric PSD matrix M. Let d=`config.dim`, T=`trace_cap`, lambda=`ridge`, h=`margin` and eta=`step_size`. The prior and starting metric are `M0=min(1,T/d) I_d`. A negative is never mined by ordinary Euclidean distance after initialization: always use the **current** metric, as it changes between rounds. Every stage uses full source training anchors, never calibration or query labels.

For each `mining_rounds` round r:

1. Traverse anchors in increasing *string* `id` order. For each anchor, group its `negative_ids` by their gallery item domain. Within each domain pick the candidate minimizing the ordered pair `(d_M(anchor,negative), negative_id)`, where strings use ordinary lexical comparison. Process domain IDs in lexical order. This creates one ordered `(anchor_id, domain_id, negative_id)` triple per anchor per represented negative domain. All positives are the corresponding `positive_id` gallery vector.
2. For every selected triple i, set `A_i=(anchor_i-positive_i)(anchor_i-positive_i)^T-(anchor_i-negative_i)(anchor_i-negative_i)^T`. Hold this mined selection fixed for the entire round. Define `F_r(M)=mean_i log(1+exp(h+trace(M A_i))) + lambda/2 ||M-M0||_F^2`. The gradient is `mean_i sigmoid(h+trace(M A_i)) A_i + lambda(M-M0)`.
3. Run exactly `gradient_steps` iterations: `M <- Pi_{PSD,trace<=T}(M - eta grad F_r(M))`. `Pi` is the Euclidean Frobenius projection: symmetrize its input, eigendecompose, clamp negative eigenvalues to zero and, if their sum exceeds T, water-fill by subtracting one common nonnegative threshold and clamping again until the sum equals T. Do not add a ridge stabilization after projection and do not round the matrix during optimization. The eigenvalues are sorted ascending in reports.
4. Report the final `F_r` evaluated after the last update, with the *round's frozen mined triples*. `switches=0` for r=0; for later rounds count triple positions whose chosen `negative_id` differs from the previous round (all other triple-position fields match). `active_rank` is the number of metric eigenvalues strictly greater than `1e-7`.

The final model is the metric **after** the last round's projected updates. `final_negative_ids` and its digest refer to the selected triples made at the **start of the final round**, not an extra mining pass after training. Hash the UTF-8 bytes of the triples in their canonical order, each encoded exactly `anchor_id|domain_id|negative_id`, joined by a single LF (`\n`) between lines, with **no final newline**. Lowercase SHA-256 hex. The digest is also reported in `audit`.

## Calibration and adversarial retrieval certificates

Every calibration and query vector is aligned using its domain's R,t, without using labels during alignment. Using the final M and full gallery, define the conformal nonconformity of calibration item q as the minimum `d_M(q,g)` over gallery records whose class is its supplied correct `label`. For each domain separately, sort its n nonconformity scores numerically ascending. Set `j=min(n-1,max(0,ceil((n+1)(1-alpha))-1))` and threshold equal to the zero-indexed `j`-th score; empirical coverage is the fraction `score <= threshold+1e-12`. This is the explicit finite-sample quantile convention, not NumPy's default interpolated percentile. Domain output order is lexical ID order. Calibration labels must never influence training or ranking other than this quantile.

For each query, rank **all** gallery records by `(d_M(q,g), gallery_id)` ascending, breaking exact distance ties by lexical gallery ID. Let g0 be best. For every other gallery candidate g calculate the certified gap

`gap(g)=d_M(q,g)-d_M(q,g0)-2*rho*||M(g0-g)||_2`.

The last term is the exact worst-case change in the distance difference for any common query perturbation with Euclidean norm at most rho (quadratic perturbation terms cancel). Let `rival_id` be the lexical ID of the candidate attaining the smallest `(gap(g),gallery_id)`. `margin` is that minimal gap and `certified=(margin>0)`. The reported `top` is the first `top_k` ranked gallery rows, in ranking order, each with `id,distance`. The prediction set contains **all** gallery IDs, in full ranking order, whose unperturbed distances do not exceed the query's domain calibration threshold `+1e-12`. `abstain` is true precisely when the certificate is not positive OR the best gallery ID is not in the prediction set. A query's own supplied `label`, if present, is ignored here.

## Request/response JSON contract

Every stdin request is an object with `op` one of `run`, `fit`, `calibrate`, `certify`, `rank`, `audit`; optional `problem` object (otherwise the default public file), optional integer `top_k` (otherwise `config.top_k`), optional `query_ids` (array of query IDs to score in **exactly this supplied order**, otherwise all query IDs sorted lexically), and optional nonnegative `rho_override` (applies to all selected queries instead of their domain's `rho_by_domain`). Unselected queries must not appear in returned retrieval/certificates arrays. These overrides never change learned alignment, metric, mining, conformal calibration or audit. `fit` returns exactly `model,mining`; `calibrate` returns exactly `calibration`; `certify` returns exactly `certificates`; `rank` returns exactly `retrieval`; `audit` returns exactly `audit`; `run` returns exactly all six report keys. Each response is a single JSON object with no additional top-level keys.

The six collected `/app/output/*.json` reports must equal the respective fields from a default public `run` request (all queries, default top_k/rho). Numeric outputs may use ordinary JSON finite numbers; key names and ordered list contents below are mandatory. Grader compares nested key sets exactly:

- `model.json`: `{alignment,metric,spectrum,loss,trace,active_rank}`. `alignment` has one row per domain sorted lexically, each exactly `{domain,rotation,shift,landmark_rmse}`. `rotation` is d by d; `shift` length d. `metric` is d by d; `spectrum` length d, ascending; `loss` is the final frozen-selection training loss; `trace` is the matrix trace; `active_rank` is an integer.
- `mining.json`: `{rounds,final_negative_ids}`. `rounds` contains exactly `mining_rounds` rows `{round,sha256,switches,loss,active_rank}` in increasing round order. `final_negative_ids` is the ordered array of `[anchor_id,domain_id,negative_id]` triples, never objects.
- `calibration.json`: `{alpha,by_domain}`. Sorted domain rows have exactly `{domain,count,threshold,rank_index,empirical_coverage}`. `count` and `rank_index` are integers.
- `certificates.json`: `{items}`. Each item contains exactly `{id,top_id,rival_id,margin,certified,rho}` in requested query order; `certified` is JSON boolean.
- `retrieval.json`: `{queries,top_k}`. Each query row exactly `{id,domain,top,prediction_set,abstain}` in requested query order, and every `top` row exactly `{id,distance}`. `prediction_set` is an array of gallery ID strings in full-distance-ranking order; `abstain` is JSON boolean.
- `audit.json`: `{train_rows,gallery_rows,calibration_rows,query_rows,domains,dim,classes,rank,mined_pairs,digest}`. Counts and dimensions are integers. `domains` is the lexical array of domain IDs. `mined_pairs=len(final_negative_ids)`; `rank=model.active_rank`; `digest` is the exact last-round digest.

All domain/record collection orders, gallery permutations, candidate ID permutations, and landmark-row permutations are semantically irrelevant. They may induce insignificant floating-point noise but cannot change chosen ID sets except for truly numerically tied candidates, which resolve lexically. Do not sort user-supplied `query_ids`.

## Acceptance and operating conditions

The grader checks public reports against a separate SciPy-based checker and runs inline hidden problems with changed dimensions, class/domain counts, feature permutations/scales, outlier landmarks, candidate geometry, model rank and calibration data. On direct numerical output it uses matrix absolute tolerance `4e-5` plus relative `3e-6`, scalar absolute `4e-5` plus relative `3e-6`, and exact integers, booleans, key sets, IDs, round digests and ordered lists. For symmetric matrices, elementwise tolerance also applies. The exact matrix/rank/digest requirements mean replaying public constants or returning an arbitrary PSD metric is not sufficient. A no-change submission without the collected reports has reward zero.
