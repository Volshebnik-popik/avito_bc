from common import *
from training_data import *
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
configs = {'a': (6, 0.35, 137, 0.12, 8), 'b': (7, 0.8, 137, 0.1, 8), 'c': (7, 0.8, 42, 0.1, 8)}
checkpoints = [120, 200]

def model(cfg, n=200):
    depth, alpha, seed, lr, l2 = cfg
    return CatBoostRegressor(iterations=n, depth=depth, learning_rate=lr, loss_function='RMSE', thread_count=4, random_seed=seed, verbose=False, allow_writing_files=False, l2_leaf_reg=l2, one_hot_max_size=16)

def cat_model(depth, it):
    return CatBoostRegressor(iterations=it, depth=depth, learning_rate=0.1, loss_function='RMSE', thread_count=4, random_seed=42, verbose=False, allow_writing_files=False, l2_leaf_reg=6, one_hot_max_size=16)
folds = {}

# три временных разбиения
for cutoff in [2, 3, 4]:
    xx, sd, idx = build(cutoff)
    tr = days[idx] < cutoff
    va = ~tr
    ti = idx[tr]
    vi = idx[va]
    vg = sd.loc[va].groupby('search_id', sort=False).size().to_numpy()
    yy = y[vi]
    pred = {}
    log('fold', cutoff, int(tr.sum()), int(va.sum()), len(vg))
    cx = catframe(xx)
    del xx
    clean()
    b = Pool(cx.loc[va], cat_features=cats)
    trainx = cx.loc[tr]
    del cx, sd
    clean()
    pp = []
    for dep, alpha, n in [(8, 1.0, 160), (6, 0.65, 220)]:
        a = Pool(trainx, y[ti] / idcg[ti] ** alpha, cat_features=cats)
        m = cat_model(dep, n)
        m.fit(a)
        pp.append(standard(m.predict(b), vg))
        del a, m
        clean()
    pred['v5'] = 0.5 * (pp[0] + pp[1])
    del pp
    log('baseline', cutoff, metric(yy, pred['v5'], vg))
    for name, cfg in configs.items():
        a = Pool(trainx, y[ti] / idcg[ti] ** cfg[1], cat_features=cats)
        m = model(cfg)
        m.fit(a)
        del a
        clean()
        for n in checkpoints:
            pred[f'{name}{n}'] = standard(m.predict(b, ntree_end=n), vg)
        log('fit', cutoff, name, [(n, round(metric(yy, pred[f'{name}{n}'], vg), 8)) for n in checkpoints])
        del m
        clean()
    for n in checkpoints:
        pred[f'seed{n}'] = 0.5 * (pred[f'b{n}'] + pred[f'c{n}'])
    folds[cutoff] = (yy, vg, pred)
    del trainx, b
    clean()
    (out / 'validation_v7_partial.json').write_text(json.dumps({str(c): {k: float(metric(yy, p, vg)) for k, p in ps.items()} for c, (yy, vg, ps) in folds.items()}, indent=2))
counts = [len(vg) for yy, vg, pred in folds.values()]

def evaluate(combo):
    scores = [float(metric(yy, sum((w * pred[k] for k, w in combo.items())), vg)) for yy, vg, pred in folds.values()]
    return (float(np.average(scores, weights=counts)), scores)
baseline = evaluate({'v5': 1.0})
log('baseline all', baseline)
trials = []

def trial(combo):
    combo = {k: float(w) for k, w in combo.items() if w > 1e-08}
    a, b = evaluate(combo)
    trials.append((a, b, combo))
    return a
for k in folds[2][2]:
    if k == 'v5':
        continue
    for w in [0.2, 0.4, 0.6, 0.8, 1.0]:
        trial({'v5': 1 - w, k: w})

# Optuna подбирает веса и количество деревьев среди готовых прогнозов
def objective(t):
    a = t.suggest_categorical('a', ['a120', 'a200'])
    s = t.suggest_categorical('seed', ['seed120', 'seed200'])
    w = t.suggest_float('new_weight', 0.1, 0.9, step=0.1)
    r = t.suggest_float('a_share', 0, 1, step=0.2)
    return trial({'v5': 1 - w, a: w * r, s: w * (1 - r)})
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)
trials.sort(key=lambda t: t[0], reverse=True)
robust = [t for t in trials if all((a >= b for a, b in zip(t[1], baseline[1])))]
best = robust[0] if robust else trials[0]
log('top', trials[:5])
log('selected', best, 'robust', bool(robust))

# сравниваем качество на выдачах.
def bysize(yy, vg, p):
    ans = {}
    gid = np.repeat(np.arange(len(vg)), vg)
    for lo, hi in [(1, 10), (11, 30), (31, 100), (101, 10000000)]:
        g = (vg >= lo) & (vg <= hi)
        take = g[gid]
        ans[f'{lo}-{hi}'] = [int(g.sum()), float(metric(yy[take], p[take], vg[g])) if g.any() else None]
    return ans
err = {str(c): {'v5': bysize(yy, vg, pred['v5']), 'v7': bysize(yy, vg, sum((w * pred[k] for k, w in best[2].items())))} for c, (yy, vg, pred) in folds.items()}
report = {'folds': {str(c): {k: float(metric(yy, p, vg)) for k, p in ps.items()} for c, (yy, vg, ps) in folds.items()}, 'groups': dict(zip(map(str, folds), counts)), 'baseline': baseline, 'selected': best, 'robust': bool(robust), 'trials': trials, 'error_by_size': err, 'configs': configs, 'optuna_trials': 30}
(out / 'validation_v7.json').write_text(json.dumps(report, indent=2))
del folds
clean()
