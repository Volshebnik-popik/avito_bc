import pandas as pd, numpy as np, os, gc, time, re
from catboost import CatBoostRegressor, Pool
import json
from rapidfuzz import fuzz
from pathlib import Path
p = Path(os.environ.get('RANKING_DATA_DIR', Path(__file__).resolve().parent / 'data')).resolve()
out = Path(os.environ.get('RANKING_OUTPUT_DIR', Path(__file__).resolve().parent / 'output')).resolve()
out.mkdir(parents=True, exist_ok=True)
st = time.time()

def log(*x):
    print(round(time.time() - st, 1), *x, flush=True)
cols = pd.read_csv(p / 'test.csv.gz', nrows=0).columns.tolist()
nums = [c for c in cols if c not in ['search_id', 'item_id', 'query', 'title']]
dt = {c: 'float32' for c in nums} | {'target': 'int8'}

# признаки объявления
def features(d):
    g = d.groupby('search_id', sort=False)
    x = d[nums].copy()
    x['size'] = g.pctr.transform('size').astype('float32')
    for c in ['pctr', 'price', 'item_age_days', 'price_vs_user_logcat_median_7d']:
        x[c + '_rank'] = g[c].rank(pct=True).astype('float32')
        x[c + '_rel'] = ((d[c] - g[c].transform('mean')) / (g[c].transform('std') + 1e-06)).astype('float32')
    x['pctr_max_ratio'] = d.pctr / (g.pctr.transform('max') + 1e-08)
    for c in ['pctr', 'price', 'item_age_days']:
        x[c + '_median'] = g[c].transform('median')
        x[c + '_medratio'] = np.log1p(d[c].clip(lower=0)) - np.log1p(x[c + '_median'].clip(lower=0))
    x['pctr_mean'] = g.pctr.transform('mean')
    x['pctr_std'] = g.pctr.transform('std')
    x['location_share'] = d.groupby(['search_id', 'location_id'], sort=False).location_id.transform('size') / x['size']
    x['price_user_abs'] = d.price_vs_user_logcat_median_7d.abs()
    q = d['query'].fillna('').str.lower()
    t = d.title.fillna('').str.lower()
    arr = np.empty((len(d), 10), dtype='float32')
    rx = re.compile('\\w+')
    digit = re.compile('\\d+')
    for i, (a, b) in enumerate(zip(q, t)):
        aa = set(rx.findall(a))
        bb = set(rx.findall(b))
        n = len(aa & bb)
        da = set(digit.findall(a))
        db = set(digit.findall(b))
        arr[i] = [len(aa), len(bb), n / max(1, len(aa)), n / max(1, len(aa | bb)), float(bool(a) and a in b), fuzz.ratio(a, b), fuzz.token_set_ratio(a, b), fuzz.partial_ratio(a, b), len(da), len(da & db) / max(1, len(da))]
    for i, c in enumerate(['q_len', 't_len', 'coverage', 'jaccard', 'substring', 'fuzz_ratio', 'fuzz_set', 'fuzz_partial', 'q_digits', 'digit_match']):
        x[c] = arr[:, i]
    return x.astype('float32')

# статистика 
def history(k, ref):
    a, b, c, e = ref
    safe = np.maximum(k, 0)
    ok = k >= 0
    n = np.where(ok, a[safe], 0)
    pos = np.where(ok, b[safe], 0)
    con = np.where(ok, c[safe], 0)
    pc = np.where(ok, e[safe], 0)
    return [np.log1p(n), (pos + 0.35) / (n + 10), (con + 0.06) / (n + 15), (pc + 1) / (n + 5), (pos + 0.35) / (pc + 2)]

# добавляем историю 
def attach(x, d, hist):
    for k, v in hist.items():
        x[k] = v
    for c in ['item_hist0', 'item_hist1', 'item_hist2', 'item_hist4', 'fuzz_set', 'coverage']:
        x[c + '_rank'] = x[c].groupby(d.search_id, sort=False).rank(pct=True).astype('float32')

# NDCG@10 с линейными весами 0, 1, 3
def metric(yy, s, group):
    starts = np.r_[0, np.cumsum(group)[:-1]]
    gid = np.repeat(np.arange(len(group)), group)
    order = np.lexsort((np.arange(len(s)), -s, gid))
    ranks = np.arange(len(s)) - np.repeat(starts, group)
    w = 1 / np.log2(np.arange(2, 12))
    top = ranks < 10
    dcg = np.bincount(gid[top], weights=yy[order[top]] * w[ranks[top]], minlength=len(group))
    idealorder = np.lexsort((np.arange(len(s)), -yy, gid))
    ideal = np.bincount(gid[top], weights=yy[idealorder[top]] * w[ranks[top]], minlength=len(group))
    return np.mean(dcg[ideal > 0] / ideal[ideal > 0])

# приводим оценки разных моделей к одному масштабу
def standard(s, g):
    starts = np.r_[0, np.cumsum(g)[:-1]]
    avg = np.add.reduceat(s, starts) / g
    sd = np.sqrt(np.maximum(np.add.reduceat(s * s, starts) / g - avg * avg, 1e-12))
    return (s - np.repeat(avg, g)) / np.repeat(sd, g)
cats = ['category', 'location_id']


def catframe(x):
    c = x.copy()
    for col in cats:
        c[col] = c[col].fillna(-1).astype('int64').astype(str)
    return c

# Освобождаем память
def clean():
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass
