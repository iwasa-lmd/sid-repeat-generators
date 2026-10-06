# Settings

Everything below is implemented in `configs/experiments.py` unless stated otherwise. Runs differ only in `--seed`.

## Task and data

| Item | Value |
|---|---|
| Input | the 20 most recent sessions of a user |
| Output | 10 items for the next session |
| Session split | listening events separated by a gap of more than 20 minutes; the first 10 tracks of a session are kept |
| Users | at least 50 sessions |
| Test | the last 10 sessions of each user, one sample per session |
| Validation | the 5 sessions before the test sessions |
| Training | all remaining consecutive session transitions (stride 5) |
| History set `H_u` | every item the user consumed before the target session |
| Music4All-Onion | 9,083 users, 31,450 interacted items (of 109,174 with content features), 90,830 test samples |
| Yambda | 6,529 users, 161,435 items (155,387 with a Semantic ID), 65,241 test samples; targets without a Semantic ID are dropped for all models |

On Yambda, targets without a Semantic ID are dropped for every model: the targets of a session are its first 10 tracks that have a Semantic ID, and samples without any are removed (65,241 test samples). `scripts/train.py` applies this when it re-evaluates a run.

## Metrics

`Recall@10`, `NDCG@10`, repeat and exploration Recall (`Recall^Rep@10`, `Recall^Exp@10`), repeat share `RepRatio_pred`, and `RepBias = RepRatio_pred - RepRatio_truth`. Repeat and exploration are defined by membership in `H_u`. `scripts/reeval_pisa.py` recomputes the repeat flags from the full history and writes `test_metrics_pisa.json`, the file used for the main table.

## Semantic IDs

| Model | Construction | Script |
|---|---|---|
| TIGER | RQ-VAE on content features, 4 codebooks of size 256 | `scripts/prepare_music4all.py`, `data/build_yambda_sid.py` |
| LETTER | RQ-VAE with collaborative and diversity losses (alpha 0.01, beta 0.0001, 500 epochs, batch 1024) | `data/build_music4all_letter_sid.py` |
| DIGER | RQ-VAE trained jointly with the recommender, initialised from `rqvae_diger_pretrain.pt` | `data/build_music4all_diger_rqvae_pretrain.py` |
| FusID | product quantisation of fused modalities (4 codes, size 256, d 128, 50 epochs, lr 0.0005, alpha 0.2) | `data/build_fusid_modality_features.py`, `data/build_music4all_fusid_sid.py` |
| RPG | OPQ, codebook size 256, 32 codebooks | `data/build_music4all_rpg_sid.py`, `data/build_yambda_rpg_sid.py` |

Content features: audio, lyrics and genre-tag features reduced to 512 dimensions for Music4All-Onion; CLMR audio embeddings (128 dimensions) for Yambda. The RQ-VAE for content Semantic IDs is trained for 100,000 iterations (batch 1024, AdamW, lr 0.001, weight decay 0.0001, k-means initialisation, commitment weight 0.25).

## Models

| Model | Setting |
|---|---|
| TIGER, LETTER, FusID | T5, 4 encoder and 4 decoder layers, d_model 128, d_ff 1024, 6 heads, d_kv 64, dropout 0.1, ReLU; Adam, lr 1e-4, batch 256, up to 200 epochs; beam width 30 |
| DIGER | same backbone and recipe; Semantic ID learned jointly (`ud_mode=frqud`, RQ-VAE lr 1e-5, Gumbel noise scale 1.0 on Music4All-Onion and 0.002 on Yambda) |
| RPG | n_embd 256, 2 layers, 4 heads, inner 512, temperature 0.07, dropout 0.2, AdamW, lr 1e-4, weight decay 0.01, 5,000 warm-up steps, batch 256, up to 50 epochs |
| SASRec | embedding 128, 2 blocks, 2 heads, FFN 512, dropout 0.2, cross-entropy loss, lr 1e-3, batch 256 |
| BERT4Rec | same sizes, cross-entropy loss, lr 1e-4, weight decay 0, batch 16, mask probability 0.15 |
| FDSA | same sizes, cross-entropy loss, lr 1e-3, batch 256, content features as side information |
| HSTU | embedding 128, 2 blocks, 2 heads, dropout 0.2, 32 position and 64 time buckets, lr 1e-3, batch 256 |
| Recency, ACT-R | training-free history rerankers; ACT-R decay 0.5 |

All models use Adam except RPG (AdamW). Mixed precision (bfloat16) is used throughout. The checkpoint with the best validation `Recall@10` is evaluated on test.

## Candidate set

Semantic IDs are built for all items with content features (109,174 on Music4All-Onion). Beam search of TIGER, LETTER, FusID and DIGER is constrained by a prefix trie to the items the attention-based baselines rank (31,450 on Music4All-Onion, 31,432 of which have a Semantic ID), so all models rank the same candidate set. The constraint is applied to validation and test decoding (`catalog_constrained=True`); `--unconstrained` in `scripts/train.py` decodes over all Semantic IDs. On Yambda every item with a Semantic ID is already in the baselines' catalog, so the constraint changes nothing there.

## Early stopping

Counted in validation evaluations. TIGER, LETTER and FusID evaluate every 3 epochs with patience 10; DIGER evaluates every epoch with patience 10; RPG every epoch with patience 10; the attention-based baselines every epoch with patience 20.

## Seeds

Seeds 42, 43 and 44. The seed controls initialisation, data order and dropout; the data split and the Semantic IDs are fixed. Tables report the mean over the three seeds.

## Role separation

| Item | Value |
|---|---|
| Repeat expert | sequence log-likelihood of each history item's Semantic ID under the frozen TIGER (`scripts/dump_tiger_repeat_scores.py`) |
| Exploration expert | co-occurrence with the k = 10 most recent history items, gamma = 1, counts within W steps of sessions that ended before the target session began; W = 3 (Music4All-Onion), 5 (Yambda) |
| Calibration | isotonic regression of each expert's scores to hit probabilities on validation data |
| Gate | logistic regression on unique-item ratio, log history length and repeat rate among the last 10 items |
| Fusion | history probabilities multiplied by `M0 * (p/(1-p))^beta` |
| Grid | `M0` in {0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.4}, `beta` in {0, 0.5, 1, 1.5} (28 settings) |
| Selection | maximise validation `Recall@10` subject to `|RepBias| <= 0.05` |

## Diagnostics

| Item | Value |
|---|---|
| Beam widths | 10 to 500 |
| Exact scoring | every unique Semantic ID scored on 1,000 test samples |
| Catalog-aligned decoding | trie-constrained beam search restricted to the items the baselines rank |
| Frontier | role-separation grid, decoding-time penalty on history Semantic ID prefixes, and sampling (temperature, top-k, nucleus) from the same trained TIGER |
