import argparse
import json
import logging
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
import numpy as np
from genrec.data.music4all_tiger import Music4AllTIGERDataset
from genrec.trainers.music4all_sasrec_trainer import compute_repeat_explore_metrics
from build_mixture_repratio_dataset import build_transition_table
logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)
N_C1 = 256
TOP_K = 10

def _ds(processed_dir, split='test'):
    return Music4AllTIGERDataset(root=processed_dir, sid_type='content', train_test_split=split, l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5)

def build_cooccur_table(user_sessions: dict, mode: str, window: int=0) -> Dict[str, Counter]:
    if mode == 'bigram':
        return build_transition_table(user_sessions)
    table: Dict[str, Counter] = defaultdict(Counter)
    for sessions in user_sessions.values():
        prev_last = None
        for sess in sessions:
            tids = sess['track_ids']
            if not tids:
                continue
            if prev_last is not None:
                table[prev_last][tids[0]] += 1
            n = len(tids)
            for i in range(n):
                hi = n if mode == 'session' else min(n, i + 1 + max(1, window))
                for j in range(i + 1, hi):
                    table[tids[i]][tids[j]] += 1
            prev_last = tids[-1]
    return dict(table)

def build_c1_transition(item_table: Dict[str, Counter], sid_index) -> np.ndarray:
    T = np.zeros((N_C1, N_C1), dtype=np.float64)
    for a, succ in item_table.items():
        sa = sid_index.get(a)
        if sa is None:
            continue
        ca = int(sa[0])
        for b, cnt in succ.items():
            sb = sid_index.get(b)
            if sb is None:
                continue
            T[ca, int(sb[0])] += cnt
    return T

def score_items(hist_tids: List[str], table: Dict[str, Counter], k: int, gamma: float) -> Counter:
    sc: Counter = Counter()
    for j in range(min(k, len(hist_tids))):
        anchor = hist_tids[-1 - j]
        w = gamma ** j
        for nb, cnt in table.get(anchor, {}).items():
            sc[nb] += w * cnt
    return sc

def topk_nonhistory(scores: Dict[str, float], hist_set, k=TOP_K, tie_pop=None) -> List[str]:
    items = [(t, s) for t, s in scores.items() if t not in hist_set]
    if tie_pop is not None:
        items.sort(key=lambda x: (-x[1], -tie_pop.get(x[0], 0)))
    else:
        items.sort(key=lambda x: -x[1])
    return [t for t, _ in items[:k]]

def eval_lists(lists_by_sid, registry) -> dict:
    preds = {}
    for sid, lst in lists_by_sid.items():
        r = registry[sid]
        preds[sid] = {'rec_track_ids': (lst + [None] * TOP_K)[:TOP_K], 'target_track_ids': r['t'], 'is_repeat_flags': r['f'], 'user_history_set': r['h']}
    m = compute_repeat_explore_metrics(preds)
    return {kk: vv for kk, vv in m.items() if not str(kk).startswith('per_user')}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed_dir', default='processed')
    p.add_argument('--n_test_sessions', type=int, default=10)
    p.add_argument('--k_list', default='1,3,5,10')
    p.add_argument('--cooccur', choices=['bigram', 'session', 'window'], default='bigram')
    p.add_argument('--window', type=int, default=5)
    p.add_argument('--select_on_valid', action='store_true')
    p.add_argument('--W_list', default='1,3,5,10,session')
    p.add_argument('--gamma_list', default='1.0,0.5')
    p.add_argument('--merge', action='store_true')
    p.add_argument('--tiger_pred', default='out/tiger/music4all/seed42/test_predictions.pkl')
    p.add_argument('--merge_configs', default='1:1.0,10:1.0')
    p.add_argument('--k_rep_list', default='4,5,6,7,8')
    p.add_argument('--personalized', action='store_true')
    p.add_argument('--scale_list', default='0.7,0.85,1.0,1.15')
    p.add_argument('--repeat_eval', action='store_true')
    p.add_argument('--fusion', action='store_true')
    p.add_argument('--repeat_ranker', default='actr_proxy', choices=['tiger', 'recency', 'freq', 'actr_proxy'])
    p.add_argument('--lam_list', default='0.3,0.4,0.5,0.6,0.7,0.8')
    p.add_argument('--calib_fusion', action='store_true')
    p.add_argument('--calib_repeat_ranker', default='actr_proxy', choices=['recency', 'actr_proxy', 'tiger', 'tiger10_recency', 'tiger10_actr_proxy'])
    p.add_argument('--calib_lam_list', default='0.6,0.8,1.0,1.2,1.4,1.7,2.0,2.5')
    p.add_argument('--calib_explore_cands', type=int, default=50)
    p.add_argument('--calib_exp_k', type=int, default=10)
    p.add_argument('--calib_exp_gamma', type=float, default=1.0)
    p.add_argument('--tiger_scores_dir', default='results/diag_bigram_explore')
    p.add_argument('--out_dir', default='results/diag_bigram_explore')
    args = p.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = [int(x) for x in args.k_list.split(',')]
    gammas = [float(x) for x in args.gamma_list.split(',')]
    ds = _ds(args.processed_dir)
    sid_index = ds.sid_index
    logger.info(f'test samples: {len(ds.samples)}')
    with open(ROOT / args.processed_dir / 'user_sessions.pkl', 'rb') as f:
        all_sessions = pickle.load(f)
    trunc = {uid: s[:max(0, len(s) - args.n_test_sessions)] for uid, s in all_sessions.items()}
    logger.info(f'building co-occur table (mode={args.cooccur} window={args.window}, leak-safe) ...')
    table = build_cooccur_table(trunc, args.cooccur, args.window)
    logger.info(f'  {len(table)} anchor tracks, {sum((len(v) for v in table.values()))} pairs')
    Tc1 = build_c1_transition(table, sid_index)
    pop = Counter()
    for s in trunc.values():
        for sess in s:
            for t in sess['track_ids']:
                pop[t] += 1
    registry, hist_by_sid, explore_c1 = ({}, {}, {})
    for s in ds.samples:
        sid = s['user_id']
        registry[sid] = {'t': s['target_track_ids'], 'f': s['is_repeat_flags'], 'h': s['user_history_set']}
        hist_by_sid[sid] = s.get('history_track_ids', [])
        cs = [int(t[0]) for t, fr in zip(s['target_sids'], s['is_repeat_flags']) if not fr]
        if cs:
            explore_c1[sid] = cs
    anchor_c1_of = {sid: int(sid_index[h[-1]][0]) if h and h[-1] in sid_index else None for sid, h in hist_by_sid.items()}
    pop_list_common = [t for t, _ in pop.most_common(2000)]
    results = []
    if args.select_on_valid:
        vds = _ds(args.processed_dir, 'valid')
        v_reg, v_hist = ({}, {})
        for s in vds.samples:
            if not any((not f for f in s['is_repeat_flags'])):
                continue
            v_reg[s['user_id']] = {'t': s['target_track_ids'], 'f': s['is_repeat_flags'], 'h': s['user_history_set']}
            v_hist[s['user_id']] = s.get('history_track_ids', [])
        del vds
        trunc_v = {uid: s[:max(0, len(s) - args.n_test_sessions - 5)] for uid, s in all_sessions.items()}
        logger.info(f'select_on_valid: {len(v_reg)} valid explore samples (grid tables from sessions[:-{args.n_test_sessions + 5}])')

        def _explore_reexp(reg, histd, tbl, k, g):
            lbs = {}
            for sid, r in reg.items():
                sc = score_items(histd[sid], tbl, k, g)
                lst = topk_nonhistory(sc, r['h'], TOP_K, tie_pop=pop)
                for t in pop_list_common:
                    if len(lst) >= TOP_K:
                        break
                    if t not in r['h'] and t not in lst:
                        lst.append(t)
                lbs[sid] = lst
            return eval_lists(lbs, reg)['Recall^Exp@10']
        grid, best = ([], None)
        for wtok in args.W_list.split(','):
            wtok = wtok.strip()
            mode = 'bigram' if wtok == '1' else 'session' if wtok == 'session' else 'window'
            w = 0 if mode != 'window' else int(wtok)
            tbl = build_cooccur_table(trunc_v, mode, w)
            npairs = sum((len(v) for v in tbl.values()))
            for k in ks:
                for g in gammas:
                    ve = _explore_reexp(v_reg, v_hist, tbl, k, g)
                    row = {'W': wtok, 'k': k, 'gamma': g, 'valid_RecallExp@10': ve, 'n_pairs': npairs}
                    grid.append(row)
                    logger.info(f'  select W={wtok} k={k} g={g}: valid R^Exp@10={ve:.4f}')
                    if best is None or ve > best['valid_RecallExp@10']:
                        best = row
            del tbl
        wtok = best['W']
        if wtok == '1':
            tbl = build_cooccur_table(trunc, 'bigram')
        elif wtok == 'session':
            tbl = build_cooccur_table(trunc, 'session')
        else:
            tbl = build_cooccur_table(trunc, 'window', int(wtok))
        te = _explore_reexp(registry, hist_by_sid, tbl, best['k'], best['gamma'])
        lbs = {}
        for sid, r in registry.items():
            sc = score_items(hist_by_sid[sid], tbl, best['k'], best['gamma'])
            lst = topk_nonhistory(sc, r['h'], TOP_K, tie_pop=pop)
            for t in pop_list_common:
                if len(lst) >= TOP_K:
                    break
                if t not in r['h'] and t not in lst:
                    lst.append(t)
            lbs[sid] = lst
        tm = eval_lists(lbs, registry)
        logger.info(f"select_on_valid BEST (valid): W={best['W']} k={best['k']} g={best['gamma']} valid R^Exp@10={best['valid_RecallExp@10']:.4f} -> test R^Exp@10={tm['Recall^Exp@10']:.4f} R@10={tm['Recall@10']:.4f}")
        results.append({'method': 'select_on_valid', 'grid': grid, 'best': best, 'test_metrics_at_best': tm})
        del tbl
    lbs = {}
    for sid, r in registry.items():
        lbs[sid] = [t for t in pop_list_common if t not in r['h']][:TOP_K]
    m = eval_lists(lbs, registry)
    results.append({'method': 'popularity', 'k': None, 'gamma': None, **m})
    logger.info(f"popularity: Recall^Exp@10={m['Recall^Exp@10']:.4f} Recall@10={m['Recall@10']:.4f} RepBias={m['RepBias']:.4f}")
    for k in ks:
        for g in gammas:
            lbs = {}
            for sid, r in registry.items():
                sc = score_items(hist_by_sid[sid], table, k, g)
                lst = topk_nonhistory(sc, r['h'], TOP_K, tie_pop=pop)
                if len(lst) < TOP_K:
                    for t in pop_list_common:
                        if len(lst) >= TOP_K:
                            break
                        if t not in r['h'] and t not in lst:
                            lst.append(t)
                lbs[sid] = lst
            m = eval_lists(lbs, registry)
            results.append({'method': 'item_bigram', 'k': k, 'gamma': g, **m})
            logger.info(f"item_bigram k={k} g={g}: Recall^Exp@10={m['Recall^Exp@10']:.4f} Recall@10={m['Recall@10']:.4f} RepBias={m['RepBias']:.4f}")
    pop_c1 = np.zeros(N_C1)
    for t, c in pop.items():
        s = sid_index.get(t)
        if s is not None:
            pop_c1[int(s[0])] += c

    def c1_hit_at_10(rank_fn) -> dict:
        hit, n = (0, 0)
        for sid, cs in explore_c1.items():
            order = rank_fn(sid)
            top = set(order[:10].tolist())
            for c in cs:
                n += 1
                hit += int(c in top)
        return {'c1_hit@10': hit / n if n else None, 'n_explore_targets': n}

    def rank_c1_bigram(sid):
        a = anchor_c1_of[sid]
        v = Tc1[a] if a is not None else pop_c1
        return np.argsort(-v, kind='stable')

    def rank_item_bigram_c1(sid):
        sc = score_items(hist_by_sid[sid], table, 3, 0.5)
        v = np.zeros(N_C1)
        for t, x in sc.items():
            s = sid_index.get(t)
            if s is not None:
                v[int(s[0])] += x
        if v.sum() == 0:
            v = pop_c1
        return np.argsort(-v, kind='stable')

    def rank_pop_c1(sid):
        return np.argsort(-pop_c1, kind='stable')
    for name, fn in [('c1_bigram', rank_c1_bigram), ('item_bigram_c1', rank_item_bigram_c1), ('popularity_c1', rank_pop_c1)]:
        h = c1_hit_at_10(fn)
        results.append({'method': name, **h})
        logger.info(f"{name}: c1_hit@10={h['c1_hit@10']:.4f}")

    def repeat_rank(sid: str, method: str) -> List[str]:
        h = hist_by_sid[sid]
        if not h:
            return []
        n = len(h)
        sc: Dict[str, float] = defaultdict(float)
        if method == 'recency':
            for i, t in enumerate(h):
                sc[t] = max(sc[t], i + 1)
        elif method == 'freq':
            for t in h:
                sc[t] += 1.0
        elif method == 'actr_proxy':
            for i, t in enumerate(h):
                sc[t] += (n - i) ** (-0.5)
        return [t for t, _ in sorted(sc.items(), key=lambda x: -x[1])]
    if args.merge:
        if args.repeat_ranker == 'tiger':
            with open(ROOT / args.tiger_pred, 'rb') as f:
                tiger_pred = pickle.load(f)
            rep_list = {sid: [t for t in tiger_pred[sid]['rec_track_ids'] if t] for sid in registry if sid in tiger_pred}
            del tiger_pred
        else:
            rep_list = {sid: repeat_rank(sid, args.repeat_ranker) for sid in registry}
        logger.info(f'repeat lists ({args.repeat_ranker}): {len(rep_list)} / {len(registry)} samples')

        def merge_quota(rep, exp, k_rep):
            rec = [t for t in rep[:k_rep] if t]
            for t in exp:
                if len(rec) >= TOP_K:
                    break
                if t not in rec:
                    rec.append(t)
            for t in rep[k_rep:]:
                if len(rec) >= TOP_K:
                    break
                if t and t not in rec:
                    rec.append(t)
            return rec[:TOP_K]
        for cfgs in args.merge_configs.split(','):
            k_, g_ = cfgs.split(':')
            k_, g_ = (int(k_), float(g_))
            exp_lists = {}
            for sid, r in registry.items():
                sc = score_items(hist_by_sid[sid], table, k_, g_)
                lst = topk_nonhistory(sc, r['h'], TOP_K, tie_pop=pop)
                for t in pop_list_common:
                    if len(lst) >= TOP_K:
                        break
                    if t not in r['h'] and t not in lst:
                        lst.append(t)
                exp_lists[sid] = lst
            for k_rep in [int(x) for x in args.k_rep_list.split(',')]:
                merged = {}
                for sid in rep_list:
                    merged[sid] = merge_quota(rep_list[sid], exp_lists[sid], k_rep)
                m = eval_lists(merged, {s: registry[s] for s in rep_list})
                row = {'method': 'merge', 'bigram_k': k_, 'bigram_gamma': g_, 'k_rep': k_rep, **m}
                results.append(row)
                win = m['Recall@10'] >= 0.155 and m['Recall^Exp@10'] >= 0.0314 and (abs(m['RepBias']) <= 0.05)
                logger.info(f"merge bigram(k={k_},g={g_}) k_rep={k_rep}: Recall@10={m['Recall@10']:.4f} Recall^Rep@10={m['Recall^Rep@10']:.4f} Recall^Exp@10={m['Recall^Exp@10']:.4f} RepBias={m['RepBias']:+.4f}  {('*** WIN ***' if win else '')}")
            if args.personalized and k_ == 10 and (g_ == 1.0):
                import gc
                from staged_mitigation_s3 import load_valid_dataset, fit_repeat_probability_model, compute_personalized_k_rep
                del all_sessions, trunc
                gc.collect()
                with open(ROOT / args.processed_dir / 'user_track_timestamps.pkl', 'rb') as f:
                    utt = pickle.load(f)
                valid_ds = load_valid_dataset(str(ROOT / args.processed_dir))
                clf = fit_repeat_probability_model(valid_ds, utt)
                for scale in [float(x) for x in args.scale_list.split(',')]:
                    k_rep_by_uid, _ = compute_personalized_k_rep(clf, ds, utt, k_rep_scale=scale)
                    kr = np.array([k_rep_by_uid.get(s, 6) for s in rep_list])
                    merged = {sid: merge_quota(rep_list[sid], exp_lists[sid], k_rep_by_uid.get(sid, 6)) for sid in rep_list}
                    m = eval_lists(merged, {s: registry[s] for s in rep_list})
                    win = m['Recall@10'] >= 0.155 and m['Recall^Exp@10'] >= 0.0314 and (abs(m['RepBias']) <= 0.05)
                    results.append({'method': 'merge_personalized', 'scale': scale, 'k_rep_mean': float(kr.mean()), **m})
                    logger.info(f"personalized scale={scale} (k_rep mean={kr.mean():.2f} hist={np.bincount(kr, minlength=11).tolist()}): Recall@10={m['Recall@10']:.4f} Recall^Rep@10={m['Recall^Rep@10']:.4f} Recall^Exp@10={m['Recall^Exp@10']:.4f} RepBias={m['RepBias']:+.4f}  {('*** WIN ***' if win else '')}")
    if args.repeat_eval:
        for method in ['tiger', 'recency', 'freq', 'actr_proxy']:
            if method == 'tiger':
                with open(ROOT / args.tiger_pred, 'rb') as f:
                    tp = pickle.load(f)
                lbs = {s: [t for t in tp[s]['rec_track_ids'] if t][:TOP_K] for s in registry if s in tp}
                del tp
            else:
                lbs = {s: repeat_rank(s, method)[:TOP_K] for s in registry}
            m = eval_lists(lbs, {s: registry[s] for s in lbs})
            results.append({'method': f'repeat_ranker:{method}', **m})
            logger.info(f"repeat_ranker {method}: Recall^Rep@10={m['Recall^Rep@10']:.4f} Recall@10={m['Recall@10']:.4f}")
    if args.fusion:
        with open(ROOT / args.tiger_pred, 'rb') as f:
            tp = pickle.load(f)
        rep_rank_by_sid = {}
        for s in registry:
            if args.repeat_ranker == 'tiger':
                rep_rank_by_sid[s] = [t for t in tp.get(s, {}).get('rec_track_ids', []) if t]
            else:
                rep_rank_by_sid[s] = repeat_rank(s, args.repeat_ranker)
        del tp
        exp_rank_by_sid = {}
        for s, r in registry.items():
            sc = score_items(hist_by_sid[s], table, 10, 1.0)
            lst = topk_nonhistory(sc, r['h'], 50, tie_pop=pop)
            for t in pop_list_common:
                if len(lst) >= 50:
                    break
                if t not in r['h'] and t not in lst:
                    lst.append(t)
            exp_rank_by_sid[s] = lst
        RRF_C = 60
        for lam in [float(x) for x in args.lam_list.split(',')]:
            merged = {}
            for s in registry:
                sc: Dict[str, float] = defaultdict(float)
                for i, t in enumerate(rep_rank_by_sid[s][:20]):
                    sc[t] += lam / (RRF_C + i + 1)
                for i, t in enumerate(exp_rank_by_sid[s][:20]):
                    sc[t] += (1 - lam) / (RRF_C + i + 1)
                merged[s] = [t for t, _ in sorted(sc.items(), key=lambda x: -x[1])[:TOP_K]]
            m = eval_lists(merged, registry)
            win = m['Recall@10'] >= 0.155 and m['Recall^Exp@10'] >= 0.0314 and (abs(m['RepBias']) <= 0.05)
            results.append({'method': 'fusion_rrf', 'repeat_ranker': args.repeat_ranker, 'lambda': lam, **m})
            logger.info(f"fusion RRF rep={args.repeat_ranker} lam={lam}: Recall@10={m['Recall@10']:.4f} Recall^Rep@10={m['Recall^Rep@10']:.4f} Recall^Exp@10={m['Recall^Exp@10']:.4f} RepBias={m['RepBias']:+.4f} RepRatio_pred={m['RepRatio_pred']:.3f}  {('*** WIN ***' if win else '')}")
    if args.calib_fusion:
        from sklearn.isotonic import IsotonicRegression
        import pickle as _pk
        method_base = args.calib_repeat_ranker
        restrict_tiger = method_base.startswith('tiger10_')
        use_tiger_logp = method_base == 'tiger'
        tiger_top, tiger_lp = (None, {'valid': {}, 'test': {}})
        if restrict_tiger:
            method_base = method_base[len('tiger10_'):]
            with open(ROOT / args.tiger_pred, 'rb') as f:
                _tp = _pk.load(f)
            tiger_top = {sid: [t for t in _tp[sid]['rec_track_ids'] if t] for sid in _tp}
            del _tp
        if use_tiger_logp:
            for sp in ('valid', 'test'):
                fp = ROOT / args.tiger_scores_dir / f'tiger_repeat_scores_{sp}.pkl'
                with open(fp, 'rb') as f:
                    tiger_lp[sp] = _pk.load(f)
                logger.info(f'tiger logp {sp}: {len(tiger_lp[sp])} samples')

        def rep_scores(hist: List[str], method: str, sid: str=None, split: str='test') -> Dict[str, float]:
            if use_tiger_logp:
                return dict(tiger_lp[split].get(sid, {}))
            n = len(hist)
            sc: Dict[str, float] = defaultdict(float)
            if method == 'recency':
                for i, t in enumerate(hist):
                    sc[t] = max(sc[t], (i + 1) / max(n, 1))
            else:
                for i, t in enumerate(hist):
                    sc[t] += (n - i) ** (-0.5)
            if restrict_tiger:
                keep = set(tiger_top.get(sid, []))
                sc = {t: sc.get(t, 1e-06) for t in keep} if keep else dict(sc)
            return sc
        NC = args.calib_explore_cands

        def exp_scores(hist: List[str], hset) -> Dict[str, float]:
            sc = score_items(hist, table, args.calib_exp_k, args.calib_exp_gamma)
            cand = sorted(((t, v) for t, v in sc.items() if t not in hset), key=lambda x: -x[1])[:NC]
            return dict(cand)
        vds = _ds(args.processed_dir, 'valid')
        xr, yr, xe, ye = ([], [], [], [])
        for s in vds.samples:
            h = s.get('history_track_ids', [])
            if not h:
                continue
            hset = set(s['user_history_set'])
            rep_t = {t for t, f in zip(s['target_track_ids'], s['is_repeat_flags']) if f}
            exp_t = {t for t, f in zip(s['target_track_ids'], s['is_repeat_flags']) if not f}
            for t, v in rep_scores(h, method_base, s['user_id'], 'valid').items():
                xr.append(v)
                yr.append(1 if t in rep_t else 0)
            for t, v in exp_scores(h, hset).items():
                xe.append(v)
                ye.append(1 if t in exp_t else 0)
        del vds
        iso_r = IsotonicRegression(out_of_bounds='clip').fit(xr, yr)
        iso_e = IsotonicRegression(out_of_bounds='clip').fit(xe, ye)
        logger.info(f'calib fit: repeat n={len(yr)} pos={np.mean(yr):.4f}, explore n={len(ye)} pos={np.mean(ye):.4f}')
        from sklearn.linear_model import LogisticRegression

        def gate_feat(h: List[str]) -> List[float]:
            n = len(h)
            if n == 0:
                return [0.0, 0.0, 0.0]
            uniq = len(set(h)) / n
            seen = set()
            rep_recent = 0
            for i, t in enumerate(h):
                if i >= n - 10 and t in seen:
                    rep_recent += 1
                seen.add(t)
            return [uniq, float(np.log1p(n)), rep_recent / min(10, n)]
        gx, gy = ([], [])
        vds2 = _ds(args.processed_dir, 'valid')
        for s in vds2.samples:
            h = s.get('history_track_ids', [])
            if not h:
                continue
            f = gate_feat(h)
            for fl in s['is_repeat_flags']:
                gx.append(f)
                gy.append(1 if fl else 0)
        del vds2
        gate = LogisticRegression(max_iter=1000).fit(gx, gy)
        logger.info(f"gate fit: n={len(gy)} rep_rate={np.mean(gy):.4f} coef={dict(zip(['uniq', 'log_n', 'rep_recent'], gate.coef_[0].round(3)))}")
        cache = {}
        for s, r in registry.items():
            h = hist_by_sid[s]
            rs = rep_scores(h, method_base, s, 'test')
            es = exp_scores(h, set(r['h']))
            rk, rv = (list(rs.keys()), list(rs.values()))
            ek, ev = (list(es.keys()), list(es.values()))
            pr = dict(zip(rk, iso_r.predict(rv))) if rk else {}
            pe = dict(zip(ek, iso_e.predict(ev))) if ek else {}
            p_hat = float(gate.predict_proba([gate_feat(h)])[0, 1])
            cache[s] = (pr, pe, p_hat)
        for M0 in [float(x) for x in args.calib_lam_list.split(',')]:
            for beta in [0.0, 0.5, 1.0, 1.5]:
                merged = {}
                for s, (pr, pe, ph) in cache.items():
                    mult = M0 * (ph / max(1e-06, 1 - ph)) ** beta
                    pool = [(t, mult * p) for t, p in pr.items()]
                    pool += [(t, p) for t, p in pe.items() if t not in pr]
                    pool.sort(key=lambda x: -x[1])
                    merged[s] = [t for t, _ in pool[:TOP_K]]
                m = eval_lists(merged, registry)
                win = m['Recall@10'] >= 0.155 and m['Recall^Exp@10'] >= 0.0314 and (abs(m['RepBias']) <= 0.05)
                results.append({'method': 'calib_fusion_gated', 'repeat_ranker': args.calib_repeat_ranker, 'M0': M0, 'beta': beta, **m})
                logger.info(f"calib_gated rep={args.calib_repeat_ranker} M0={M0} beta={beta}: R@10={m['Recall@10']:.4f} R^Rep={m['Recall^Rep@10']:.4f} R^Exp={m['Recall^Exp@10']:.4f} RepBias={m['RepBias']:+.4f} RRpred={m['RepRatio_pred']:.3f}  {('*** WIN ***' if win else '')}")
    with open(out_dir / 'results.json', 'w') as f:
        json.dump({'results': results, 'refs': {'S2_RecallExp@10': 0.0117, 'SASRec_RecallExp@10': 0.0314, 'TIGER_raw_c1_hit@10': 0.2103, 'oracle_RecallExp@10_S2': 0.173}, 'note': 'Exploration-only list (no repeat quota).'}, f, indent=2, ensure_ascii=False)
    logger.info(f"-> {out_dir / 'results.json'}")
if __name__ == '__main__':
    main()
