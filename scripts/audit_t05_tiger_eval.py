import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import torch
from genrec.data.music4all_tiger import Music4AllTIGERDataset, history_track_id_set
from genrec.trainers.music4all_tiger_trainer import evaluate_session_tiger
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from staged_mitigation_s1 import CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, load_model
N_TEST, N_VALID = (10, 5)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='out/tiger/music4all/seed42/best_model.pt')
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--splits', default='valid,test')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--beam_size', type=int, default=30)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(str(ROOT / args.checkpoint), device)
    out_dir = ROOT / 'results/audit/t05'
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(','):
        ds = Music4AllTIGERDataset(root=args.processed_dir, sid_type='content', train_test_split=split, l_history=20, k_target=10, min_sessions=50, n_test_sessions=N_TEST, n_valid_sessions=N_VALID, train_step=5)
        history_sets = {}
        for uid, sessions in ds._user_sessions.items():
            n = len(sessions)
            if split == 'valid' and n > N_TEST + N_VALID:
                for i in range(N_VALID):
                    history_sets[f'{uid}@{i}'] = history_track_id_set(sessions, n - N_TEST - N_VALID + i)
            if split == 'test' and n > N_TEST:
                for i in range(N_TEST):
                    history_sets[f'{uid}@{i}'] = history_track_id_set(sessions, n - N_TEST + i)
        preds = evaluate_session_tiger(model, ds, device, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS, beam_size=args.beam_size, eval_batch_size=args.batch_size, history_sets=history_sets)
        metrics = {k: v for k, v in compute_repeat_explore_metrics(preds).items() if not str(k).startswith('per_user')}
        slots = sum((len(p['rec_track_ids'][:10]) for p in preds.values()))
        none = sum((1 for p in preds.values() for t in p['rec_track_ids'][:10] if t is None))
        metrics['invalid_slot_rate'] = none / max(1, slots)
        metrics['checkpoint'] = args.checkpoint
        metrics['beam_size'] = args.beam_size
        with open(out_dir / f'tiger_{split}_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        print(split, json.dumps(metrics), flush=True)
if __name__ == '__main__':
    main()
