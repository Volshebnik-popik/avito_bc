from common import *
import sys, subprocess, shutil, json
model_dir = Path(os.environ.get('RANKING_MODEL_DIR', out))
cats = ['category', 'location_id']
report = json.loads((Path(__file__).resolve().parent / 'validation_v7.json').read_text())
combo = {}
for k, w in report['selected'][2].items():
    if k.startswith('seed'):
        for s in ['b', 'c']:
            combo[s + k[4:]] = combo.get(s + k[4:], 0) + w / 2
    else:
        combo[k] = combo.get(k, 0) + w
models = {}
for k in combo:
    if k == 'v5':
        continue
    model = CatBoostRegressor()
    model.load_model(str(model_dir / f'catboost_v7_{k}.cbm'))
    models[k] = model
log('load reference')
d = pd.read_csv(p / 'train.csv.gz', usecols=['item_id', 'query', 'pctr', 'target'], dtype=dt)
refs = {}
mappings = {}
y = d.target.to_numpy()
pc = d.pctr.to_numpy()
for name, series in [('item', d.item_id), ('query', d['query'].fillna(''))]:
    key, un = pd.factorize(series, sort=False)
    mappings[name] = pd.Index(un)
    n = len(un)
    refs[name] = [np.bincount(key, weights=w, minlength=n).astype('float32') for w in [None, y > 0, y == 3, pc]]
    del key, un
    del series
del d, y, pc
clean()
log('read test')
d = pd.read_csv(p / 'test.csv.gz', dtype=dt)
old = pd.read_csv(out / 'submission_v5.csv') if 'v5' in combo else None
if old is not None:
    assert old.search_id.equals(d.search_id) and old.item_id.equals(d.item_id)
sizes = d.groupby('search_id', sort=False).size().to_numpy()
ends = np.cumsum(sizes)
start = 0
filename = out / 'submission_v7_work.csv'
packed = out / 'submission_v7_work.txt'
filename.unlink(missing_ok=True)
packed.unlink(missing_ok=True)

# обрабатываем тест блоками
while start < len(d):
    i = np.searchsorted(ends, start + 140000, side='left')
    end = int(ends[min(i, len(ends) - 1)])
    part = d.iloc[start:end].reset_index(drop=True)
    hist = {}
    for name in refs:
        series = part.item_id if name == 'item' else part['query'].fillna('')
        k = mappings[name].get_indexer(series)
        for j, v in enumerate(history(k, refs[name])):
            hist[name + '_hist' + str(j)] = v.astype('float32')
    x = features(part)
    attach(x, part, hist)
    group = part.groupby('search_id', sort=False).size().to_numpy()
    pool = Pool(catframe(x), cat_features=cats)
    score = np.zeros(len(part)) if old is None else combo['v5'] * old.score.iloc[start:end].to_numpy()
    for k, m in models.items():
        score += combo[k] * standard(m.predict(pool), group)
    assert np.isfinite(score).all()
    part['score'] = score
    part[['search_id', 'item_id', 'score']].to_csv(filename, mode='a', header=start == 0, index=False)
    del part, x, pool, score, hist
    clean()
    log('predicted', end, 'of', len(d))
    start = end
assert sum((1 for _ in filename.open())) == len(d) + 1
log('packing')
del d, old, models, refs, mappings
clean()
subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'pack_submission.py'), str(filename), '--candidates', str(p / 'test.csv.gz'), '--output', str(packed)], check=True)

# публикуем результат
for a, b in [(filename, out / 'submission_v7.csv'), (packed, out / 'submission-top10-v7.txt')]:
    shutil.copyfile(a, str(b) + '.tmp')
    Path(str(b) + '.tmp').replace(b)
log('done')
filename.unlink(missing_ok=True)
packed.unlink(missing_ok=True)
