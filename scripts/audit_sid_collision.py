import json
import pickle
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
N_TEST, K_TARGET, MIN_SESSIONS = (10, 10, 50)
DATASETS = {'music4all': (ROOT / 'processed', ['content', 'letter', 'fusid', 'rpg']), 'yambda': (ROOT / 'processed/yambda', ['content', 'letter', 'rpg'])}

def collision_partners(index, order):
    groups = defaultdict(list)
    for tid in order:
        groups[tuple(index[tid])].append(tid)
    partners, unreachable = ({}, set())
    for members in groups.values():
        if len(members) > 1:
            unreachable.update(members[1:])
            for t in members:
                partners[t] = [m for m in members if m != t]
    return (partners, unreachable, len(groups))

def main():
    out = {}
    for ds, (root, sid_types) in DATASETS.items():
        with open(root / 'user_sessions.pkl', 'rb') as f:
            user_sessions = pickle.load(f)
        users = [u for u, s in user_sessions.items() if len(s) >= MIN_SESSIONS]
        with open(root / 'index_content.json') as f:
            content = json.load(f)
        sources = [(st, root / f'index_{st}.json', None) for st in sid_types]
        if ds == 'music4all':
            with open(root / 'music4all_track_ids.json') as f:
                sources.append(('diger', ROOT / 'results/audit/index_diger.json', json.load(f)))
        indices = {}
        for st, p, order in sources:
            if not p.exists():
                continue
            with open(p) as f:
                idx = json.load(f)
            partners, unreachable, n_unique = collision_partners(idx, order if order is not None else sorted(idx))
            indices[st] = (idx, partners, unreachable, {'items': len(idx), 'unique_sids': n_unique, 'collision_rate': 1 - n_unique / len(idx), 'items_in_collision': len(partners), 'items_unreachable': len(unreachable)})
        cnt = defaultdict(lambda: defaultdict(int))
        raw = defaultdict(int)
        for u in users:
            sessions = user_sessions[u]
            n = len(sessions)
            hist = {t for s in sessions[:n - N_TEST] for t in s['track_ids']}
            for i in range(N_TEST):
                tids = sessions[n - N_TEST + i]['track_ids']
                for t in tids:
                    side = 'rep' if t in hist else 'exp'
                    raw[f'{side}_all'] += 1
                    raw[f'{side}_no_content_sid'] += t not in content
                targets = [t for t in tids if t in content][:K_TARGET]
                for t in targets:
                    side = 'rep' if t in hist else 'exp'
                    for st, (idx, partners, unreachable, _) in indices.items():
                        c = cnt[st]
                        c[f'{side}_targets'] += 1
                        if t not in idx:
                            c[f'{side}_no_sid'] += 1
                            continue
                        c[f'{side}_unreachable'] += t in unreachable
                        ps = partners.get(t)
                        if ps:
                            c[f'{side}_collided'] += 1
                            c[f'{side}_partner_in_history'] += any((p in hist for p in ps))
                hist |= set(tids)
        res = {'raw_session_tracks': {'repeat_tracks': raw['rep_all'], 'explore_tracks': raw['exp_all'], 'repeat_no_content_sid_rate': raw['rep_no_content_sid'] / raw['rep_all'], 'explore_no_content_sid_rate': raw['exp_no_content_sid'] / raw['exp_all']}}
        for st, (_, _, _, meta) in indices.items():
            c = cnt[st]
            r = dict(meta)
            for side, name in (('rep', 'repeat'), ('exp', 'explore')):
                n_t = c[f'{side}_targets']
                n_c = c[f'{side}_collided']
                r[f'{name}_targets'] = n_t
                r[f'{name}_no_sid_rate'] = c[f'{side}_no_sid'] / n_t
                r[f'{name}_collided_rate'] = n_c / n_t
                r[f'{name}_unreachable_rate'] = c[f'{side}_unreachable'] / n_t
                r[f'{name}_collided_partner_in_history_rate'] = c[f'{side}_partner_in_history'] / n_c if n_c else 0.0
            res[st] = r
        out[ds] = res
        print(ds, json.dumps(res, indent=2))
        del user_sessions, indices
    (ROOT / 'results/audit').mkdir(parents=True, exist_ok=True)
    with open(ROOT / 'results/audit/sid_collision.json', 'w') as f:
        json.dump(out, f, indent=2)
if __name__ == '__main__':
    main()
