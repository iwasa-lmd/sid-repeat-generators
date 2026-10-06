SEEDS = (42, 43, 44)

PROCESSED_DIR = {"music4all": "processed", "yambda": "processed/yambda"}

DATA_PARAMS = dict(
    l_history=20,
    k_target=10,
    min_sessions=50,
    fast=False,
    n_test_sessions=10,
    n_valid_sessions=5,
    train_step=5,
)

TIGER_FAMILY = dict(
    DATA_PARAMS,
    epochs=200,
    batch_size=256,
    infer_batch_size=64,
    learning_rate=1e-4,
    weight_decay=0.0,
    num_layers=4,
    num_decoder_layers=4,
    d_model=128,
    d_ff=1024,
    num_heads=6,
    d_kv=64,
    dropout_rate=0.1,
    feed_forward_proj="relu",
    codebook_size=256,
    sem_id_dim=4,
    beam_size=30,
    eval_valid_every_n_epochs=3,
    early_stop_patience=10,
    wandb_logging=False,
    amp_dtype="bfloat16",
    resume=True,
)

DIGER = {k: v for k, v in TIGER_FAMILY.items() if k != "wandb_logging"}
DIGER.update(early_stop_patience=10, eval_valid_every_n_epochs=1, ud_mode="frqud")

DIGER_DATASET = {
    "music4all": dict(
        content_features_path="processed/music4all_features.pt",
        content_track_ids_path="processed/music4all_track_ids.json",
        rqvae_pretrained_path="processed/rqvae_content/rqvae_diger_pretrain.pt",
        content_dim=512,
        num_workers=4,
        fixed_gumbel_noise_scale=1.0,
    ),
    "yambda": dict(
        content_features_path="processed/yambda/yambda_clmr_features.pt",
        content_track_ids_path="processed/yambda/yambda_clmr_item_ids.json",
        rqvae_pretrained_path="processed/yambda/rqvae_content/rqvae_diger_pretrain.pt",
        content_dim=128,
        num_workers=1,
        fixed_gumbel_noise_scale=0.002,
    ),
}

RPG = dict(
    DATA_PARAMS,
    n_embd=256,
    n_layer=2,
    n_head=4,
    n_inner=512,
    temperature=0.07,
    embd_pdrop=0.2,
    attn_pdrop=0.2,
    resid_pdrop=0.0,
    epochs=50,
    batch_size=256,
    eval_batch_size=64,
    learning_rate=1e-4,
    weight_decay=0.01,
    warmup_steps=5000,
    max_grad_norm=1.0,
    patience=10,
    eval_every_epoch=1,
    sid_type="rpg",
    codebook_size=256,
    top_k=10,
    graph_eval_batch_size=32,
    wandb_logging=False,
    amp=True,
    mixed_precision_type="bf16",
)

RPG_DATASET = {
    "music4all": dict(eval_with_graph=True),
    "yambda": dict(eval_with_graph=False),
}

ATTENTION_BASELINES = {
    "sasrec": dict(trainer="genrec.trainers.music4all_sasrec_trainer", fn="train", kwargs=dict(loss_type="ce")),
    "bert4rec": dict(
        trainer="genrec.trainers.bert4rec_trainer",
        fn="train",
        kwargs=dict(loss_type="ce", batch_size=16, weight_decay=0.0),
    ),
    "fdsa": dict(trainer="genrec.trainers.music4all_fdsa_trainer", fn="train", kwargs={}),
    "hstu": dict(trainer="genrec.trainers.music4all_hstu_trainer", fn="train_hstu", kwargs={}),
}

FDSA_FEATURES = {
    "music4all": dict(
        feat_path="processed/music4all_features.pt",
        feat_track_ids_path="processed/music4all_track_ids.json",
    ),
    "yambda": dict(
        feat_path="processed/yambda/yambda_clmr_features.pt",
        feat_track_ids_path="processed/yambda/yambda_clmr_item_ids.json",
    ),
}

SID_MODELS = {"tiger": "content", "letter": "letter", "fusid": "fusid"}

MODELS = ("tiger", "letter", "fusid", "diger", "rpg", "sasrec", "bert4rec", "fdsa", "hstu")
UNSUPPORTED = {("fusid", "yambda")}

ALIGN_ARGS = {"yambda": ["--align_index", "processed/yambda/index_content.json"]}
