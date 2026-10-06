import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import experiments as cfg


def resolve(model, dataset, seed):
    processed = str(ROOT / cfg.PROCESSED_DIR[dataset])
    save_dir = str(ROOT / "out" / model / dataset / f"seed{seed}")
    if model in cfg.SID_MODELS:
        kwargs = dict(cfg.TIGER_FAMILY, sid_type=cfg.SID_MODELS[model])
        module, fn = "genrec.trainers.music4all_tiger_trainer", "train"
    elif model == "diger":
        kwargs = dict(cfg.DIGER, **cfg.DIGER_DATASET[dataset])
        for key in ("content_features_path", "content_track_ids_path", "rqvae_pretrained_path"):
            kwargs[key] = str(ROOT / kwargs[key])
        module, fn = "genrec.trainers.music4all_diger_trainer", "train"
    elif model == "rpg":
        kwargs = dict(cfg.RPG, **cfg.RPG_DATASET[dataset])
        module, fn = "genrec.trainers.music4all_rpg_trainer", "train_rpg"
    else:
        spec = cfg.ATTENTION_BASELINES[model]
        kwargs = dict(spec["kwargs"])
        if model == "fdsa":
            kwargs.update({k: str(ROOT / v) for k, v in cfg.FDSA_FEATURES[dataset].items()})
        module, fn = spec["trainer"], spec["fn"]
    kwargs.update(processed_dir=processed, save_dir=save_dir, seed=seed)
    return module, fn, kwargs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=cfg.MODELS, required=True)
    p.add_argument("--dataset", choices=sorted(cfg.PROCESSED_DIR), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--eval_every", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--unconstrained", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()
    if (args.model, args.dataset) in cfg.UNSUPPORTED:
        sys.exit(f"{args.model} is not available for {args.dataset}")
    module, fn, kwargs = resolve(args.model, args.dataset, args.seed)
    if args.epochs is not None:
        kwargs["epochs"] = args.epochs
    if args.eval_every is not None and "eval_valid_every_n_epochs" in kwargs:
        kwargs["eval_valid_every_n_epochs"] = args.eval_every
    if args.patience is not None:
        for key in ("early_stop_patience", "patience"):
            if key in kwargs:
                kwargs[key] = args.patience
    if args.unconstrained:
        kwargs["catalog_constrained"] = False
    if args.fast:
        kwargs["fast"] = True
    if not args.resume and "resume" in kwargs:
        kwargs["resume"] = False
    print(json.dumps({"module": module, "fn": fn, **kwargs}, indent=1, default=str), flush=True)
    if args.dry_run:
        return
    done = Path(kwargs["save_dir"]) / "test_metrics.json"
    if done.exists() and args.resume:
        print(f"skip: {done} exists", flush=True)
        return
    import gin

    gin.clear_config()
    getattr(importlib.import_module(module), fn)(**kwargs)
    import subprocess

    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "reeval_pisa.py"), "--run_dirs", kwargs["save_dir"], "--processed_dir", cfg.PROCESSED_DIR[args.dataset], *cfg.ALIGN_ARGS.get(args.dataset, [])],
        check=True,
    )


if __name__ == "__main__":
    main()
