# Правки ноутбука mlisovyi/feature-engineering-lighgbm-with-f1-macro для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
из рабочей папки с `train_part.csv` и `test_part.csv` (tools/parts.py).

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` — обучающая и отложенная части
  по домохозяйствам (20.10/9).
- Вывод: в ячейку 38 дописана посылка голосования `vc_w0` при `voting = 'soft'` в `out/vc_w0_soft.csv`
  (строки в порядке `test_part.csv`); ячейки 56–58 (семь посылок с датой в имени, `!ls`) пропущены.
- Пропущены ячейки 24–25 (корреляции и тепловая карта), 49–54 (важность по gain и SHAP, графики).
- Совместимость, без изменения логики:
  - снят импорт matplotlib и seaborn (только графики);
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года
    (иначе `replace` yes/no → 1/0 в строковой колонке pandas 3 не проходит);
  - метрика автора (ячейка 28): `predictions.reshape(n_classes, -1)` → `predictions.T` — LightGBM 4 передаёт
    матрицу (n, классы), старый передавал плоский вектор по классам, и reshape автора делал из него ту же матрицу
    (классы, n);
  - `train_single_model` (ячейка 34): `early_stopping_rounds` из `fit_params` → `lgb.early_stopping(300,
    verbose=False)` в callbacks, `verbose` убран (LightGBM 4 не принимает их в `fit`); `fit_params` копируется,
    чтобы новый callback ранней остановки создавался на каждую модель. `silent` оставлен: LightGBM 4 только
    предупреждает о неизвестном параметре.
  - LightGBM 4 не учитывает обучающую выборку из `eval_set` при ранней остановке (LightGBM 2 учитывал); это
    дрейф версии, одинаковый в адаптере и в оригинале.
- Шумовой запуск (`patches-noise.json`): то же плюс `outer_seed` 314 → 315 и seed моделей внешнего цикла
  `314+n_outer_fold` → `315+n_outer_fold` (внутренний цикл на голосование не влияет). Это seed 315 адаптера.
