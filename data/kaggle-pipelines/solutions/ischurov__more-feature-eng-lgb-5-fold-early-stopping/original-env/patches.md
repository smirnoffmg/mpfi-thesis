# Правки ноутбука ischurov/more-feature-eng-lgb-5-fold-early-stopping для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
из рабочей папки с частями `tools/parts.py`.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` — обучающая и отложенная части
  по домохозяйствам (20.10/9).
- Вывод: `output.csv` → `out/output.csv`.
- Пропущена ячейка 15 (печать важности признаков; на предсказания не влияет).
- Совместимость, без изменения логики: `groupper.mean()` и `groupper.std()` → `numeric_only=True` (pandas 2+
  падает на текстовых колонках `Id`, `dependency`, `edjefe`, `edjefa`; pandas автора молча их отбрасывал, а
  берутся из результата только числовые колонки); `early_stopping_rounds=20` в `fit` → callback
  `lgb.early_stopping(20)` (LightGBM 4). В режиме DART LightGBM ранней остановки не делает (предупреждение
  «Early stopping is not available in dart mode»), обучаются все 500 деревьев — и в оригинале, и в адаптере.
- Незасеянный шаг автора (решение 01.11 (a)): `StratifiedKFold(n_splits=5, shuffle=True)` получает
  `random_state=0` в запуске автора (`patches.json`) и `random_state=1` в шумовом запуске
  (`patches-noise.json`; файлы различаются только этим). Сиды LightGBM автор не задавал и они остаются по
  умолчанию, как и в адаптере, где сид модели идёт только в разбиение на фолды.
