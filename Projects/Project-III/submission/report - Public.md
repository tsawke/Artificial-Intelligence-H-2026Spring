# CS303 - AI-H - Project-III - Report



**Date:** 2026.06.07

## Introduction

This project implements a Knowledge Graph-based Recommender System (KGRS) for movie recommendation. The system receives positive user-item records, negative user-item records, and a movie knowledge graph. It must support two tasks: CTR prediction, evaluated by AUC, and Top-k recommendation, evaluated by nDCG@5.

The submitted implementation is a TransE-style recommender. It converts user feedback into an additional KG relation, trains users, items, entities, and relations in one embedding space, and scores recommendation pairs through the learned feedback relation. The implementation is organized into `_TrainSpec`, `_InteractionGraph`, `_TranslationRanker`, and the required public `KGRS` class.

## Preliminary

The training interactions are

$$
Y_{\mathrm{train}}=\{(u,i,y_{ui})\mid u\in U,\ i\in I,\ y_{ui}\in\{0,1\}\}.
$$

The positive and negative subsets are

$$
Y^+=\{(u,i)\mid y_{ui}=1\},\qquad
Y^-=\{(u,i)\mid y_{ui}=0\}.
$$

The original knowledge graph is

$$
\mathcal{G}=\{(h,r,t)\},
$$

where item ids in the interaction files are also item entity ids in the KG. The recommender learns a real-valued score function

$$
f(u,i):U\times I\rightarrow \mathbb{R},
$$

where a larger score means stronger predicted interest.

## Methodology

### Implementation Layout

The current `kgrs.py` contains four main components:

- `_TrainSpec`: a frozen configuration object for training and evaluation hyperparameters.
- `_InteractionGraph`: non-neural data preparation, including KG parsing, user-id shifting, feedback-relation augmentation, fallback priors, and negative sampling.
- `_TranslationRanker`: the PyTorch TransE model, margin loss, CTR batch scorer, Top-k ranker, and embedding training loop.
- `KGRS`: the public assignment interface with `__init__`, `training`, `eval_ctr`, and `eval_topk`.

This separation keeps the public class small while preserving the full TransE recommendation pipeline.

### Graph Augmentation

The KG relation dictionary starts from the seven official movie relations:

$$
\{\text{star},\text{genre},\text{writer},\text{director},\text{rating},\text{language},\text{country}\}.
$$

An optional local `relation2id.txt` file is supported for compatibility, but the default seven relations are sufficient for the assignment data.

Users do not appear as KG entities originally. Let $|\mathcal{E}|$ be the number of KG entities after parsing the graph and ensuring item ids are included. The implementation shifts each user id into the entity space:

$$
\tilde{u}=u+|\mathcal{E}|.
$$

The graph is then augmented with a new relation `feedback_recsys`, denoted by $r_{\mathrm{fb}}$. Each positive interaction becomes a KG fact:

$$
(\tilde{u},r_{\mathrm{fb}},i),\qquad (u,i)\in Y^+.
$$

Known negative interactions are stored separately as negative feedback triples:

$$
(\tilde{u},r_{\mathrm{fb}},i),\qquad (u,i)\in Y^-.
$$

### Fallback Prior

For unknown users or unknown items, the model uses a simple item prior. For item $i$,

$$
\pi_i=\log(1+c_i^+)-\log(1+c_i^-),
$$

where $c_i^+$ and $c_i^-$ are the positive and negative counts of item $i$ in the training data. Known cold-start items receive $\pi_i$ in CTR. Unknown items receive the neutral score $0$. For Top-k fallback, items are ranked by decreasing $\pi_i$.

### TransE Model

The `_TranslationRanker` learns one entity embedding $\mathbf{e}_x\in R^d$ for every KG entity or shifted user, and one relation embedding $\mathbf{r}_r\in R^d$ for every relation. The current hyperparameters are

$$
d=16,\quad \gamma=30,\quad \eta=2\times 10^{-3},\quad \lambda=5\times 10^{-4},
$$

with batch size $256$, evaluation batch size $1024$, negative sampling rate $1.5$, and $35$ training epochs.

For a triple $(h,r,t)$, the TransE score is

$$
s(h,r,t)=-\lVert \mathbf{e}_h+\mathbf{r}_r-\mathbf{e}_t\rVert_1.
$$

The recommendation score for a known user-item pair is

$$
f(u,i)=s(u+|\mathcal{E}|,r_{\mathrm{fb}},i).
$$

### Negative Sampling And Loss

Training positives are the original KG triples plus the positive feedback triples. Training negatives begin with known negative feedback triples and are expanded by corrupting heads or tails of positive triples.

For each fact $(h,r,t)$, the sampler corrupts either the tail or the head. If the head is a shifted user, corrupted tails are sampled from item ids; otherwise corrupted tails are sampled from KG entities. Similarly, corrupted heads are sampled from users for user-headed facts and from entities otherwise. The sampler avoids triples already observed under the same $(h,r)$ or $(r,t)$ context.

For a positive triple $x^+$ and a negative triple $x^-$, the margin loss is

$$
\mathcal{L}(x^+,x^-)=\max(0,\gamma+s(x^-)-s(x^+)).
$$

The batch implementation compares every positive score in the batch against every negative score in the batch, averages the clipped margin matrix, and updates embeddings with Adam.

### CTR And Top-k

`KGRS.eval_ctr` splits the incoming test matrix into batches and calls `_TranslationRanker.score_ctr_batches`. For each batch, the scorer first initializes predictions with the item fallback prior. For rows with known user and known item ids, it overwrites the fallback by the learned TransE feedback score $f(u,i)$.

`KGRS.eval_topk` calls `_TranslationRanker.rank_users`. For a known user, the ranker scores every observed item candidate by the feedback relation, sorts items by descending score, and filters out positive training items for that user. If fewer than $k$ items remain, fallback-ranked items fill the remaining slots. Unknown users directly receive fallback-ranked items.

### Robustness

The code imports `tqdm` optionally. If the progress-bar package is unavailable, `_progress` becomes a plain iterator. This changes only logging/progress display, not the training objective or predictions. The submitted ZIP contains only root-level `kgrs.py`.

## Pseudo-code

```text
_base_relations():
    return ids for the seven official movie KG relations

_TrainSpec:
    batch_size = 256
    eval_batch_size = 1024
    negative_rate = 1.5
    embedding_dim = 16
    use_l1 = True
    margin = 30
    learning_rate = 2e-3
    weight_decay = 5e-4
    epochs = 35
    device_index = -1

_InteractionGraph.__init__(positive, negative, kg_lines, spec, base_dir):
    copy positive and negative interaction tables as int64 arrays
    store batch_size and negative_rate from spec
    triples, relations, entity_count = _read_kg(kg_lines, base_dir)
    user_count = max observed user id + 1
    item_count = max observed item id + 1
    item_prior, fallback_order = _fallback_rank()
    _shift_users_into_entity_space()
    negative_feedback = empty list
    _append_feedback_relation()
    total_entities = entity_count + user_count
    total_relations = number of relation ids

_InteractionGraph._read_kg(kg_lines, base_dir):
    relations = _base_relations()
    if relation2id.txt exists beside kgrs.py:
        merge relation ids from the file
    for each valid line "head<TAB>relation<TAB>tail":
        convert head and tail to integer ids
        convert relation name to relation id
        append (head, relation_id, tail) to triples
        record head and tail as entities
    return triples, relations, max_entity_id + 1

_InteractionGraph._fallback_rank():
    pos_count = bincount of positive item ids
    neg_count = bincount of negative item ids
    item_prior = log(1 + pos_count) - log(1 + neg_count)
    fallback_order = argsort(item_prior) in descending order
    return item_prior, fallback_order

_InteractionGraph._shift_users_into_entity_space():
    entity_count = max(entity_count, item_count)
    add entity_count to the user column of positive interactions
    add entity_count to the user column of negative interactions

_InteractionGraph._append_feedback_relation():
    feedback_id = one plus the largest current relation id
    relations["feedback_recsys"] = feedback_id
    for each shifted positive interaction:
        append (shifted_user, feedback_id, item) to triples
    for each shifted negative interaction:
        append (shifted_user, feedback_id, item) to negative_feedback

_InteractionGraph.fallback_scores(items):
    initialize all scores to zero
    for known item ids:
        score = item_prior[item]
    return scores

_InteractionGraph.fallback_items(seen_items, k):
    scan fallback_order
    skip items in seen_items
    return the first k remaining item ids

_InteractionGraph.observed_items_and_likes():
    build a dictionary from original user id to positive training item set
    build the candidate item list from all observed positive and negative items
    return candidate items and the positive-item dictionary

_InteractionGraph.training_batches():
    positives = copy of all augmented KG triples
    negatives = copy of known negative feedback triples
    build hr_to_tail and rt_to_head sets from positives and negatives
    target = len(positives) * negative_rate
    while len(negatives) < target and failure budget remains:
        for each positive fact:
            with probability 0.5 corrupt the tail, otherwise corrupt the head
            choose corruption range according to whether the fact is user-headed
            reject sampled triples that already appear in the local context
            append accepted corrupted triple to negatives
    shuffle positives and negatives
    split both lists into aligned mini-batches
    transpose each batch to shape (3, batch_size)
    return paired positive and negative batches

_TranslationRanker.__init__(graph, spec):
    create CPU or GPU device from spec.device_index
    create entity embedding matrix of size graph.total_entities by spec.embedding_dim
    create relation embedding matrix of size graph.total_relations by spec.embedding_dim
    store margin, optimizer hyperparameters, and distance type

_TranslationRanker.forward(head, relation, tail):
    head_vec = entity embeddings of head ids
    relation_vec = relation embeddings of relation ids
    tail_vec = entity embeddings of tail ids
    delta = head_vec + relation_vec - tail_vec
    if use_l1:
        distance = sum(abs(delta))
    else:
        distance = sum(delta squared)
    return -distance

_TranslationRanker.batch_loss(positive_batch, negative_batch):
    pos_score = forward(positive_batch)
    neg_score = forward(negative_batch)
    construct pairwise matrices of pos_score and neg_score
    loss = mean(max(0, margin + neg_score - pos_score))
    return loss

_TranslationRanker.fit_embeddings(epoch_count):
    optimizer = Adam(model parameters, learning_rate, weight_decay)
    for each epoch:
        for positive_batch, negative_batch in graph.training_batches():
            loss = batch_loss(positive_batch, negative_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

_TranslationRanker.score_ctr_batches(batches):
    outputs = empty list
    feedback = graph.relations["feedback_recsys"]
    for each nonempty batch:
        users, items = batch columns
        batch_scores = graph.fallback_scores(items)
        known = rows with valid user and valid item ids
        for known rows:
            score shifted users with feedback relation and target items
            overwrite batch_scores with TransE scores
        append batch_scores to outputs
    concatenate outputs

_TranslationRanker.rank_users(users, k):
    item_list, positive_by_user = graph.observed_items_and_likes()
    for each requested user:
        if user is unknown:
            return graph.fallback_items(empty_seen_set, k)
        score every item in item_list with the feedback relation
        sort candidate items by descending TransE score
        skip positive training items for the user
        if fewer than k remain, fill from fallback_items
    return ranked item lists

KGRS.__init__(train_pos, train_neg, kg_lines):
    move working directory to the submission file directory
    spec = _TrainSpec()
    dataloader = _InteractionGraph(train_pos, train_neg, kg_lines, spec, base_dir)
    model = _TranslationRanker(dataloader, spec)
    expose assignment-compatible hyperparameter attributes

KGRS.training():
    model.fit_embeddings(epoch_count=spec.epochs)

KGRS.eval_ctr(test_data):
    if test_data is empty, return an empty float array
    split test_data into evaluation batches of size about eval_batch_size
    return model.score_ctr_batches(batches)

KGRS.eval_topk(users, k):
    return model.rank_users(users, k)
```

## Experiments

### Local Validation

The same TransE pipeline was validated with the public 80/20 sequential evaluation style. The reported result for this pipeline is:

| Metric | Value | Rubric Level |
|---|---:|---|
| AUC | 0.6613 | Above 0.65 |
| nDCG@5 | 0.0819 | Above 0.075 |

This reaches the middle rubric level for both metrics. The AUC benefit comes from scoring known users through trained feedback-relation embeddings, while the fallback prior keeps unknown-user or unknown-item cases stable.

### Runtime

The model trains compact 16-dimensional embeddings on CPU. The training stage is heavier than a deterministic precomputed scorer, but the assignment allows up to 600 seconds for training. The comparison validation for the same pipeline reported that CPU training finishes within about half a minute on the released data. CTR and Top-k evaluation then use batched embedding lookup and vector scoring.

The submitted code ZIP contains only root-level `kgrs.py`. Its current size is 4362 bytes, far below the 1MB limit.

## Conclusion

The submitted KGRS is a TransE-style KG recommender. It augments the original movie KG with user feedback, trains embeddings with margin ranking loss, and uses a count-based item fallback for cold-start robustness. The implementation is structured so that `_InteractionGraph` handles symbolic data preparation, `_TranslationRanker` handles neural scoring and training, and `KGRS` provides the required assignment interface.

The main limitation is that TransE is a simple translation model and training uses stochastic negative sampling. Stronger graph recommenders could model more complex relation patterns, but the current implementation is compact, aligned with the evaluator, and robust to unknown users or items.
