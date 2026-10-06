import argparse
import heapq
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_bigram_explore import ROOT, _ds, build_cooccur_table, score_items
from staged_mitigation_s1 import CODEBOOK_SIZE, DEFAULT_MODEL_CONFIG, MAX_HISTORY_TOKENS, SEM_ID_DIM, load_model
from audit_t07_fusion_ablation import gate_feat
from genrec.models.sasrec import SASRec
from genrec.models.tiger import Tiger
from genrec.data.music4all_session import Music4AllSASRecDataset, build_item_mapping, music4all_sasrec_eval_collate, music4all_sasrec_train_collate
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.trainers.music4all_tiger_trainer import build_sid_to_track_id_map, sids_to_track_ids, tiger_eval_collate, tiger_train_collate
TOP_K, N_TEST, MAX_SEQ = (10, 10, 200)

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def timed_batches(samples, batch_size, warmup, fn):
    times = []
    n_batches = (len(samples) + batch_size - 1) // batch_size
    warmup = min(warmup, n_batches - 1)
    for bi, start in enumerate(range(0, len(samples), batch_size)):
        batch = samples[start:start + batch_size]
        sync()
        t0 = time.perf_counter()
        fn(batch)
        sync()
        if bi >= warmup:
            times.append((time.perf_counter() - t0, len(batch)))
    return times

def latency_stats(times):
    per = np.array([t / n for t, n in times]) * 1000
    return {'median_ms': float(np.median(per)), 'p90_ms': float(np.percentile(per, 90)), 'p99_ms': float(np.percentile(per, 99)), 'n_batches': len(times)}

def throughput(times):
    return float(sum((n for _, n in times)) / sum((t for t, _ in times)))

def measure(name, samples, fn, args, result, gpu):
    entry = {}
    if gpu and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    entry['batch1'] = latency_stats(timed_batches(samples, 1, args.warmup, fn))
    entry['batch64_samples_per_s'] = throughput(timed_batches(samples, 64, 2, fn))
    if gpu and torch.cuda.is_available():
        entry['peak_gpu_mem_MiB'] = torch.cuda.max_memory_allocated() / 2 ** 20
    result['inference'][name] = entry
    print(name, json.dumps(entry), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--processed_dir', default='processed')
    ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--tiger_ckpt', required=True)
    ap.add_argument('--sasrec_ckpt', required=True)
    ap.add_argument('--n_samples', type=int, default=2000)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--train_steps', type=int, default=300)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    result = {'tag': args.tag, 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'n_samples': args.n_samples, 'inference': {}, 'preprocess': {}, 'training': {}}
    with open(ROOT / args.processed_dir / 'user_sessions.pkl', 'rb') as f:
        sessions = pickle.load(f)
    trunc = {u: s[:max(0, len(s) - N_TEST)] for u, s in sessions.items()}
    t0 = time.perf_counter()
    table = build_cooccur_table(trunc, 'window', args.window)
    build_s = time.perf_counter() - t0
    pop = Counter((t for s in trunc.values() for sess in s for t in sess['track_ids']))
    del trunc
    result['preprocess']['cooc_table'] = {'window': args.window, 'build_seconds': build_s, 'anchors': len(table), 'pairs': int(sum((len(v) for v in table.values()))), 'pickle_MiB': len(pickle.dumps(table, protocol=pickle.HIGHEST_PROTOCOL)) / 2 ** 20}
    print('cooc_table', json.dumps(result['preprocess']['cooc_table']), flush=True)
    pop_common = [t for t, _ in pop.most_common(2000)]
    ds = _ds(args.processed_dir, 'test')
    samples = ds.samples[:args.n_samples]
    tiger = load_model(str(ROOT / args.tiger_ckpt), device)
    sid_map = build_sid_to_track_id_map(ds.codebooks, ds.track_id_list)

    def tiger_beam(batch):
        b = tiger_eval_collate(batch, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            preds = tiger.generate(input_ids=b['input_ids'].to(device), attention_mask=b['attention_mask'].to(device), num_beams=30)
        preds = preds[:, 1:].reshape(len(batch), 30, SEM_ID_DIM).cpu()
        for i in range(len(batch)):
            sids_to_track_ids(preds[i], ds.codebooks, ds.track_id_list, CODEBOOK_SIZE, SEM_ID_DIM, sid_to_track_id=sid_map)
    measure('tiger_beam30', samples, tiger_beam, args, result, gpu=True)

    def cooc_list(s, n):
        sc = score_items(s.get('history_track_ids', []), table, 10, 1.0)
        hset = s['user_history_set']
        top = heapq.nlargest(n, ((v, pop.get(t, 0), t) for t, v in sc.items() if t not in hset))
        items, scores = ([t for _, _, t in top], [v for v, _, _ in top])
        for t in pop_common:
            if len(items) >= n:
                break
            if t not in hset and t not in sc:
                items.append(t)
                scores.append(0.0)
        return (items, np.array(scores, dtype=float))
    measure('cooc', samples, lambda batch: [cooc_list(s, TOP_K) for s in batch], args, result, gpu=False)
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    xr = rng.normal(-8, 3, 200000)
    iso_r = IsotonicRegression(out_of_bounds='clip').fit(xr, (rng.random(xr.size) < 1 / (1 + np.exp(-xr - 6))).astype(int))
    xe = rng.exponential(20, 200000)
    iso_e = IsotonicRegression(out_of_bounds='clip').fit(xe, (rng.random(xe.size) < np.minimum(1, xe / 400)).astype(int))
    gx = rng.random((50000, 3))
    gate = LogisticRegression(max_iter=1000).fit(gx, (rng.random(50000) < gx[:, 0]).astype(int))
    M0, beta = (0.07, 1.5)

    def fusion(batch):
        b = tiger_eval_collate(batch, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            input_ids, attn = (b['input_ids'].to(device), b['attention_mask'].to(device))
            enc_h = tiger.model.encoder(input_ids=input_ids, attention_mask=attn)[0]
            labels, owner, items_by = ([], [], [])
            for bi, s in enumerate(batch):
                hist = [t for t in dict.fromkeys(s.get('history_track_ids', [])) if t in ds.sid_index][:200]
                items_by.append(hist)
                for t in hist:
                    labels.append([int(ds.sid_index[t][j]) + j * CODEBOOK_SIZE + 1 for j in range(SEM_ID_DIM)])
                    owner.append(bi)
            lab = torch.tensor(labels, dtype=torch.long, device=device)
            own = torch.tensor(owner, dtype=torch.long, device=device)
            out = tiger.model(encoder_outputs=(enc_h[own],), attention_mask=attn[own], decoder_input_ids=tiger.model._shift_right(lab))
            lp = F.log_softmax(out.logits.float(), dim=-1).gather(-1, lab.unsqueeze(-1)).squeeze(-1).sum(-1)
        lp = lp.cpu().numpy()
        pos = 0
        for bi, s in enumerate(batch):
            n = len(items_by[bi])
            rep_items, rep_sc = (items_by[bi], lp[pos:pos + n])
            pos += n
            exp_items, exp_sc = cooc_list(s, 50)
            p_hat = float(gate.predict_proba([gate_feat(s.get('history_track_ids', []))])[0, 1])
            mult = M0 * (p_hat / max(1e-06, 1 - p_hat)) ** beta
            scores = np.concatenate([mult * iso_r.predict(rep_sc) if n else np.array([]), iso_e.predict(exp_sc) if len(exp_sc) else np.array([])])
            order = np.argsort(-scores, kind='stable')[:TOP_K]
            _ = [(rep_items + exp_items)[i] for i in order]
    measure('fusion', samples, fusion, args, result, gpu=True)
    del tiger
    item_mapping = build_item_mapping(sessions, min_sessions=50, fast=False)
    sasrec = SASRec(num_items=len(item_mapping), max_seq_len=MAX_SEQ, embed_dim=128, num_heads=2, num_blocks=2, ffn_dim=512, dropout=0.2, loss_type='ce').to(device)
    sasrec.load_state_dict(torch.load(ROOT / args.sasrec_ckpt, map_location=device))
    sasrec.eval()
    sds = Music4AllSASRecDataset(root=str(ROOT / args.processed_dir), train_test_split='test', l_history=20, k_target=10, min_sessions=50, fast=False, max_users=None, item_mapping=item_mapping, n_test_sessions=10, n_valid_sessions=5, train_step=5)
    s_samples = [sds[i] for i in range(min(args.n_samples, len(sds)))]

    def sasrec_top(batch):
        b = music4all_sasrec_eval_collate(batch, MAX_SEQ)
        with torch.no_grad():
            logits = sasrec.predict_last_logits(b['input_ids'].to(device)).float()
            logits[:, 0] = float('-inf')
            torch.topk(logits, TOP_K, dim=-1)[1].cpu()
    measure('sasrec', s_samples, sasrec_top, args, result, gpu=True)
    del sasrec
    if args.train and device.type == 'cuda':
        tr = Music4AllTIGERDataset(root=args.processed_dir, sid_type='content', train_test_split='train', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)
        dl = DataLoader(tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, collate_fn=lambda b: tiger_train_collate(b, CODEBOOK_SIZE, SEM_ID_DIM, MAX_HISTORY_TOKENS))
        model = Tiger(DEFAULT_MODEL_CONFIG).to(device)
        model.model.gradient_checkpointing_enable()
        opt = torch.optim.Adam(model.parameters(), lr=0.0001)
        scaler = torch.cuda.amp.GradScaler()
        model.train()
        torch.cuda.reset_peak_memory_stats()
        step_times = []
        it = iter(dl)
        for step in range(args.train_steps):
            batch = next(it)
            sync()
            t0 = time.perf_counter()
            opt.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=batch['labels'].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sync()
            if step >= 20:
                step_times.append(time.perf_counter() - t0)
        sec = float(np.median(step_times))
        valid_n = len(_ds(args.processed_dir, 'valid').samples)
        result['training']['tiger'] = {'batches_per_epoch': len(dl), 'median_step_seconds_gpu': sec, 'epoch_hours_train_steps_only': sec * len(dl) / 3600, 'valid_beam30_eval_hours': valid_n / result['inference']['tiger_beam30']['batch64_samples_per_s'] / 3600, 'peak_gpu_mem_MiB': torch.cuda.max_memory_allocated() / 2 ** 20, 'note': 'step time covers GPU compute only (excludes DataLoader waiting)'}
        print('train tiger', json.dumps(result['training']['tiger']), flush=True)
        del model, opt, dl, tr
        str_ds = Music4AllSASRecDataset(root=str(ROOT / args.processed_dir), train_test_split='train', l_history=20, k_target=10, min_sessions=50, fast=False, max_users=None, item_mapping=item_mapping, n_test_sessions=10, n_valid_sessions=5, train_step=5)
        sdl = DataLoader(str_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, collate_fn=lambda b: music4all_sasrec_train_collate(b, MAX_SEQ, num_items=0))
        smodel = SASRec(num_items=len(item_mapping), max_seq_len=MAX_SEQ, embed_dim=128, num_heads=2, num_blocks=2, ffn_dim=512, dropout=0.2, loss_type='ce').to(device)
        sopt = torch.optim.Adam(smodel.parameters(), lr=0.001)
        smodel.train()
        torch.cuda.reset_peak_memory_stats()
        step_times = []
        it = iter(sdl)
        for step in range(args.train_steps):
            batch = next(it)
            sync()
            t0 = time.perf_counter()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _, loss = smodel(batch['input_ids'].to(device), batch['targets'].to(device), None)
            loss.backward()
            sopt.step()
            sopt.zero_grad()
            sync()
            if step >= 20:
                step_times.append(time.perf_counter() - t0)
        sec = float(np.median(step_times))
        result['training']['sasrec'] = {'batches_per_epoch': len(sdl), 'median_step_seconds_gpu': sec, 'epoch_hours_train_steps_only': sec * len(sdl) / 3600, 'peak_gpu_mem_MiB': torch.cuda.max_memory_allocated() / 2 ** 20}
        print('train sasrec', json.dumps(result['training']['sasrec']), flush=True)
    out = ROOT / f'results/audit/t07/cost_{args.tag}.json'
    with open(out, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'-> {out}')
if __name__ == '__main__':
    main()
