# Autoregressive Semantic ID Recommenders Become Repeat Generators in Music Streaming

Anonymous code release for a double-blind submission. Datasets and trained models are not included.

## Layout

| Path | Content |
|---|---|
| `genrec/` | models (TIGER, DIGER, FusID, RPG, SASRec, BERT4Rec, FDSA, HSTU, RQ-VAE) and trainers |
| `data/` | session building, content features and Semantic-ID construction |
| `configs/experiments.py` | every training setting, one place |
| `scripts/train.py` | single entry point for training and test evaluation |
| `scripts/run_seeds.sh` | the same configuration for several seeds |
| `scripts/audit_*.py`, `scripts/diag_*.py` | analyses behind the tables and figures |
| `plots/` | figure scripts |
| `third_party/RQ-VAE-Recommender/` | RQ-VAE modules used for content Semantic IDs (MIT licence) |
| `SETTINGS.md` | settings of the paper, mapped to the code |
| `supplement.pdf` | supplementary material of the paper |

## Setup

```
pip install -r requirements.txt
```

Datasets are not redistributed. Download Music4All-Onion with LFM-2b listening events, and the Yambda 50M flat multi-event listens, from their official sources.

## Data preparation

Music4All-Onion:

```
python scripts/prepare_music4all.py --data_dir /path/to/music4all_onion_and_lfm2b
python data/build_music4all_letter_sid.py
python data/build_fusid_modality_features.py --data_dir /path/to/music4all_onion_and_lfm2b
python data/build_music4all_fusid_sid.py
python data/build_music4all_rpg_sid.py
python data/build_music4all_diger_rqvae_pretrain.py
```

Yambda:

```
python data/preprocess_yambda.py --data_dir /path/to/yambda --output_dir processed/yambda
python data/build_yambda_sid.py
python data/build_music4all_letter_sid.py --processed_dir processed/yambda --feat_filename yambda_clmr_features.pt --track_ids_filename yambda_clmr_item_ids.json
python data/build_yambda_rpg_sid.py
python data/build_music4all_diger_rqvae_pretrain.py --features_path processed/yambda/yambda_clmr_features.pt --track_ids_path processed/yambda/yambda_clmr_item_ids.json --ckpt_dir processed/yambda/rqvae_content
```

Semantic IDs are built once and shared by all seeds. The seed only changes model initialisation, batching and dropout during training.

## Training and evaluation

Models: `tiger letter fusid diger rpg sasrec bert4rec fdsa hstu`. Datasets: `music4all yambda` (`fusid` is Music4All-Onion only).

```
python scripts/train.py --model tiger --dataset music4all --seed 42
scripts/run_seeds.sh tiger music4all
scripts/run_seeds.sh sasrec yambda 42 43 44
```

For the training curves, set `TIGER_EPOCH_CKPT_DIR` to also save one checkpoint per epoch; the per-epoch exact scoring of the paper uses these checkpoints with `scripts/audit_h4_mass_compare.py --checkpoint`. On Yambda, test targets without a Semantic ID are dropped for every model (`reeval_pisa.py --align_index`).

Results are written to `out/<model>/<dataset>/seed<seed>/` (`test_metrics_pisa.json`, `test_predictions.pkl`, `best_model.pt`). Re-running with the same arguments resumes an interrupted run. Decoding of the Semantic-ID models is restricted to the baselines' catalog by default, in training-time validation and test evaluation as well as in `scripts/tiger_ablation.py` (beam widths, sampling, decoding-time penalty); `--unconstrained` turns this off in both. The training curves use `--eval_every 1` (validation after every epoch); `--patience` overrides the early-stopping patience. `--dry_run` prints the resolved configuration without training; `--fast --epochs 1` is a quick smoke test.

## Analyses

Each script prints its arguments with `--help`. Checkpoint arguments default to `out/<model>/<dataset>/seed42/`.

| Paper element | Script |
|---|---|
| Table 1: confidence intervals, seed aggregation | `scripts/audit_bootstrap_seeds.py`, `scripts/audit_table1_seeds.py` |
| Exploration targets seen in training | `scripts/audit_a2_unseen_items_seeds.py` |
| Beam width, per-sample TIGER evaluation | `scripts/audit_t05_tiger_eval.py` |
| Beam width, sampling and decoding-time penalty sweeps | `scripts/tiger_ablation.py` (writes `results/ablation/`), `plots/plot_repexp_frontier.py` |
| Exploration-only ranking by exact probabilities | `scripts/audit_h4_masked_explore.py` |
| Distribution shape (exact scoring) | `scripts/audit_h4_exact_mass.py`, `scripts/audit_h4_mass_compare.py`, `scripts/audit_h4_tiger_temperature.py` |
| Independent code heads (no autoregression) | `scripts/run_e2_parallel_fullscore.py`, `scripts/audit_e2_parallel_full_scoring.py` |
| Failure localisation by SID code | `scripts/audit_t06_code_position.py`, `scripts/audit_t06_summary.py`, `scripts/audit_t06_cluster_baseline.py`, `scripts/audit_c1_frequency_baseline.py`, `scripts/diag_oracle_c1_probe.py`, `scripts/diag_bigram_explore.py` |
| Strata by historical repeat rate | `scripts/audit_stratified.py`, `plots/plot_strata_repshare.py` |
| Role separation | `scripts/dump_tiger_repeat_scores.py`, `scripts/timesafe_cooc.py`, `scripts/audit_cooc_hparam_ts.py`, `scripts/audit_t07_fusion_ablation.py`, `scripts/audit_t07_selection_rules.py`, `scripts/audit_t08_explore_expert.py` |
| Role separation: confidence intervals, ACT-R comparison | `scripts/audit_t07_bootstrap_main.py`, `scripts/audit_t07_tiger_vs_actr.py` |
| Supplement: cost, SID collisions, strata over seeds, full ablation | `scripts/audit_t07_cost.py`, `scripts/audit_sid_collision.py`, `scripts/audit_strata_seeds.py`, `scripts/audit_ablation_full_seeds.py` |
| Supplement: first-code rerankers, SASRec scores, completion and temperature checks | `scripts/diag_c1_reranker.py`, `scripts/audit_dump_sasrec_scores.py`, `scripts/audit_h4_completion.py`, `scripts/audit_h4_sasrec_T.py` |
| Prediction health checks | `scripts/audit_pred_health.py` |
| Frontier figure | `plots/plot_repexp_frontier.py` |
| Training curves | `plots/plot_training_curves.py` |

## Licence

MIT. `third_party/RQ-VAE-Recommender` keeps its own licence file.
