from common import *
log('load')
d = pd.read_csv(p / 'train.csv.gz', dtype=dt)
assert d.search_id.is_monotonic_increasing
assert d.groupby('search_id', sort=False).day.nunique().max() == 1
all_day = d.day.to_numpy()
yall = d.target.to_numpy()
pc = d.pctr.to_numpy()
gs = d.groupby('search_id', sort=False).size().to_numpy()
starts = np.r_[0, np.cumsum(gs)[:-1]]

# считаем идеальную DCG 
n3 = np.add.reduceat((yall == 3).astype(int), starts)
n1 = np.add.reduceat((yall == 1).astype(int), starts)
cum = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
ideal = 2 * cum[np.minimum(n3, 10)] + cum[np.minimum(n3 + n1, 10)]

# для обучения оставляем выдачи, в которых было хотя бы одно действие
keep = np.flatnonzero(np.repeat(ideal > 0, gs))
idcg = np.repeat(ideal, gs)[keep].astype('float32')
sizes = np.repeat(gs, gs)[keep].astype('float32')
y = yall[keep]
days = all_day[keep]
refs = {}
mappings = {}
codes = {}
for name, series in [('item', d.item_id), ('query', d['query'].fillna(''))]:
    key, un = pd.factorize(series, sort=False)
    codes[name] = key.astype('int32')
    mappings[name] = pd.Index(un)
    del key, un

# количество показов и сумма pctr.
def stats(name, sel):
    key = codes[name][sel]
    n = len(mappings[name])
    return [np.bincount(key, weights=w, minlength=n).astype('float32') for w in [None, yall[sel] > 0, yall[sel] == 3, pc[sel]]]
for name in codes:
    refs[name] = stats(name, np.ones(len(d), bool))
small = d.iloc[keep].reset_index(drop=True)
del d, series
clean()
log('base features', len(small), np.unique(days, return_counts=True))
base = features(small)
clean()
log('base done', base.shape)

# Из истории для обучающей строки исключаем её собственный день
def build(cutoff):
    idx = np.flatnonzero(days <= cutoff) if cutoff < 5 else np.arange(len(days))
    hist = {}
    fold_days = days[idx]
    for name in codes:
        vals = np.zeros((len(idx), 5), dtype='float32')
        for dd in np.unique(fold_days):
            at = fold_days == dd
            sel = (all_day < cutoff) & (all_day != dd)
            vals[at] = np.array(history(codes[name][keep[idx[at]]], stats(name, sel))).T
        for j in range(5):
            hist[name + '_hist' + str(j)] = vals[:, j].copy()
        del vals
    xx = base.iloc[idx].reset_index(drop=True).copy()
    sd = small.iloc[idx].reset_index(drop=True)
    attach(xx, sd, hist)
    del hist
    clean()
    return (xx, sd, idx)
