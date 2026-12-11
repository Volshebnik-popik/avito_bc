"""Train the five final CatBoost models from the original dataset."""
from common import *
from training_data import build, y, idcg
import training_data as td

# параметры  моделей: имя, глубина, alpha, деревья, seed, learning rate, L2
CONFIGS = [('catboost_v5_d8_160', 8, 1.0, 160, 42, 0.1, 6), ('catboost_v5_soft_220', 6, 0.65, 220, 42, 0.1, 6), ('catboost_v7_a200', 6, 0.35, 200, 137, 0.12, 8), ('catboost_v7_b200', 7, 0.8, 200, 137, 0.1, 8), ('catboost_v7_c200', 7, 0.8, 200, 42, 0.1, 8)]
xx, sd, idx = build(5)
cx = catframe(xx)

# считаем разные варианты целевой переменной
labels = {a: y[idx] / idcg[idx] ** a for a in {cfg[2] for cfg in CONFIGS}}
del xx, sd, idx, y, idcg
for name in ('base', 'small', 'codes', 'yall', 'pc', 'all_day', 'refs', 'mappings', 'days', 'y', 'idcg', 'sizes', 'keep', 'gs', 'starts', 'n3', 'n1', 'ideal'):
    td.__dict__.pop(name, None)
clean()

# обучаем модели по очереди, чтобы не хранить все Pool в памяти
for name, depth, alpha, n, seed, lr, l2 in CONFIGS:
    pool = Pool(cx, labels[alpha], cat_features=cats)
    model = CatBoostRegressor(iterations=n, depth=depth, learning_rate=lr, loss_function='RMSE', thread_count=4, random_seed=seed, verbose=False, allow_writing_files=False, l2_leaf_reg=l2, one_hot_max_size=16)
    model.fit(pool)
    model.save_model(str(out / (name + '.cbm')))
    del pool, model
    clean()
    log('saved', name)
