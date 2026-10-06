import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.models.tiger_nar import TigerNAR
from genrec.trainers.music4all_tiger_trainer import tiger_eval_collate
N_TEST, N_VALID, L_HISTORY, K = (10, 5, 20, 10)

def load_eval_module():
    spec = importlib.util.spec_from_file_location('repeat_explore_eval', ROOT / 'eval/repeat_explore_eval.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def history_sets(processed_dir):
    with open(ROOT / processed_dir / 'user_sessions.pkl', 'rb') as f:
        user_sessions = pickle.load(f)
    out = {}
    for uid, sessions in user_sessions.items():
        n = len(sessions)
        if n < 50:
            continue
        hist = {t for s in sessions[:n - N_TEST] for t in s['track_ids']}
        for i in range(N_TEST):
            out[f'{uid}@{i}'] = set(hist)
            hist |= set(sessions[n - N_TEST + i]['track_ids'])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='out/tiger_nar/music4all/content_v2/best_model.pt')
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--sid_type', default='content')
    ap.add_argument('--out_dir', default='out/tiger_nar/music4all/content_v2_fullscore')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--d_model', type=int, default=128)
    ap.add_argument('--codebook_size', type=int, default=256)
    ap.add_argument('--sem_id_dim', type=int, default=4)
    ap.add_argument('--report', default='results/audit/e2_parallel_full_scoring.json')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = Music4AllTIGERDataset(root=str(ROOT / args.processed_dir), sid_type=args.sid_type, train_test_split='test', l_history=L_HISTORY, k_target=K, min_sessions=50, n_test_sessions=N_TEST, n_valid_sessions=N_VALID)
    max_history_tokens = L_HISTORY * K * args.sem_id_dim
    model = TigerNAR({'d_model': args.d_model, 'codebook_size': args.codebook_size, 'sem_id_dim': args.sem_id_dim, 'num_layers': 4, 'num_decoder_layers': 4, 'd_ff': 1024, 'num_heads': 6, 'dropout_rate': 0.1, 'vocab_size': args.codebook_size * args.sem_id_dim + 1})
    state = torch.load(ROOT / args.checkpoint, map_location='cpu', weights_only=False)
    state = state.get('model_state_dict', state.get('state_dict', state))
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing, f'Unloaded parameters: {missing[:5]}'
    print(f'load_state_dict: missing={len(missing)} unexpected={len(unexpected)}')
    model.to(device).eval()
    codes = np.asarray(ds.codebooks, dtype=np.int64)
    track_ids = list(ds.track_id_list)
    first_of_sid, rep_mask = ({}, np.zeros(len(track_ids), dtype=bool))
    for i, row in enumerate(codes):
        key = tuple((int(x) for x in row))
        if key not in first_of_sid:
            first_of_sid[key] = i
            rep_mask[i] = True
    print(f'catalog: {len(track_ids)} items, {rep_mask.sum()} unique SIDs (collision rate {1 - rep_mask.sum() / len(track_ids):.4f})')
    codes_t = torch.from_numpy(codes).to(device)
    rep_idx = torch.from_numpy(np.flatnonzero(rep_mask)).to(device)
    collate = lambda idxs: tiger_eval_collate([ds.samples[i] for i in idxs], args.codebook_size, args.sem_id_dim, max_history_tokens)
    loader = DataLoader(list(range(len(ds.samples))), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    preds = {variant: {} for variant in ('unique_sid', 'all_items')}
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in tqdm(loader, desc='E2 full scoring'):
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            head_logits = model._head_logits(input_ids, attn)
            lp = [F.log_softmax(h.float(), dim=-1) for h in head_logits]
            scores = torch.zeros(input_ids.size(0), codes_t.size(0), device=device)
            for d in range(args.sem_id_dim):
                scores += lp[d][:, codes_t[:, d]]
            for variant in ('unique_sid', 'all_items'):
                s = scores if variant == 'all_items' else scores[:, rep_idx]
                top = s.topk(K, dim=-1).indices.cpu().numpy()
                for j, meta_i in enumerate(batch['meta']):
                    idxs = top[j] if variant == 'all_items' else np.flatnonzero(rep_mask)[top[j]]
                    preds[variant][meta_i['user_id']] = {'rec_track_ids': [track_ids[int(x)] for x in idxs], 'target_track_ids': meta_i['target_track_ids'], 'is_repeat_flags': meta_i['is_repeat_flags']}
    ev = load_eval_module()
    hs = history_sets(args.processed_dir)
    report = {'checkpoint': args.checkpoint, 'n_items': len(track_ids), 'n_unique_sids': int(rep_mask.sum())}
    for variant, p in preds.items():
        for key, e in p.items():
            e['user_history_set'] = hs[str(key)]
        m = ev.evaluate_all(p, sid_type='item_id')
        report[variant] = {k: float(v) if isinstance(v, (int, float)) else v for k, v in m.items()}
        print(f'\n[{variant}] ' + json.dumps(report[variant], indent=1))
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'test_predictions.pkl', 'wb') as f:
        pickle.dump(preds['unique_sid'], f)
    with open(out_dir / 'test_metrics_pisa.json', 'w') as f:
        json.dump(report['unique_sid'], f, indent=2)
    with open(ROOT / args.report, 'w') as f:
        json.dump(report, f, indent=2)
    print('\nwrote', out_dir, 'and', args.report)
if __name__ == '__main__':
    main()
