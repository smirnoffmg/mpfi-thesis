# Правки ноутбука scirpus/hybrid-jeepy-and-lgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
из рабочей папки сверки: пути относительные.

- Ввод: `../input/application_train.csv` и `application_test.csv` → `input/`: обучающая и отложенная части общего
  разбиения (20.10/2), только колонки таблицы заявок (`tools/parts.py` пишет кадр адаптера со средними побочных
  таблиц, они отрезаны). Побочные таблицы (`bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`,
  `credit_card_balance`, `installments_payments`) — целиком, как их читал автор (ссылки на файлы соревнования):
  генетической программе нужны one-hot колонки категорий, которых нет ни у одного клиента кадра
  (`ty__Interbank_credit`, `NAME_GOODS_CATEGORY_House_Construction`); левое соединение оставляет клиентов кадра.
- Вывод: `hybrid.csv` → `seed_a/hybrid.csv` (`patches.json`) и `seed_b/hybrid.csv` (`patches-noise.json`).
- Ячейки не пропускаются.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2018 года (иначе `dtype == 'object'` не находит текстовые колонки); `groupby(...).mean()` →
  `mean(numeric_only=True)` у bureau, previous_application, POS_CASH и credit_card (старый pandas сам отбрасывал
  строковые колонки); `str.replace(..., regex=True)` в ячейке 4 (в 2018 году регулярное выражение по умолчанию);
  `alldata[c].fillna(..., inplace=True)` → присваивание (в pandas 3 цепочка с inplace ничего не меняет);
  `verbose`, `early_stopping_rounds` в `fit` → callbacks LightGBM 4 (`early_stopping(100)`, `log_evaluation(100)`),
  импорт `lightgbm`. `silent=-1` оставлен: LightGBM 4.7 принимает его как неизвестный параметр без действия.
- Шумовой запуск (`patches-noise.json`): в `LGBMClassifier` добавлен `random_state=1`; у автора seed LightGBM не задан.
- Сверка: `compare.py` берёт за эталон `seed_a`. Seed автора не существует (LightGBM по умолчанию), поэтому сверка
  проведена при seed 1 с обеих сторон: запуск `patches-noise.json` лежит в `seed_a`, запуск `patches.json` — в `seed_b`.
  Сверка с незасеянным запуском автора при seed 0 адаптера записана в `check.json` (e71.note).
