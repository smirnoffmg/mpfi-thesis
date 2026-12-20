# Правки ноутбука iamtalos/machine-learning-end-to-end для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: пути `/kaggle/input/shelter-animal-outcomes/train.csv.gz` и `test.csv.gz` → обучающая и отложенная части
  общего разбиения (`train_part.csv`, `test_part.csv`); `sample_submission` нигде не используется, читается `test_part.csv`.
  `OutcomeSubtype` в таблице соревнования (E65) уже нет, поэтому его удаление в `preprocess_dataset` — с `errors='ignore'`.
- Вывод: посылка ячейки 52 пишется в `seed_a/` (`seed_b/`), печатается выбранная комбинация `bestHParams[-1]`.
- Пропущены ячейки 11, 12, 21–33 (EDA и графики), 37–39 (базовый лес, не посылается), 51 (отчёт CV и тепловая карта),
  54–55 (графики частичной зависимости, pdpbox), 57–60 (пустые). Ячейки 42–44 (случайный перебор комбинаций признаков)
  оставлены: ячейка 46 берёт `bestFeatures[-1]`, хотя тут же заменяет его фиксированным списком.
- Совместимость, без изменения логики: `tqdm.notebook` → `tqdm` (нет ipywidgets); сняты импорты `IPython.display.Math`,
  matplotlib и seaborn (только графики, функция тепловой карты определяется, но не вызывается);
  `df['Name'].fillna('NO_NAME', inplace=True)` → присваивание (в pandas 3 copy-on-write цепочка с `inplace` не пишет
  в таблицу, а pandas 1.0 автора писал); `dt.weekofyear` (удалён) → `dt.isocalendar().week.astype('int64')`;
  `applymap` (удалён в pandas 3) → `map` в `calcLogLossError` и в двух строках без эффекта (ячейки 44, 48).
- Seed: автор не задаёт ни `random_state` лесов, ни перемешивания сетки (`hyperCombinations.sample(frac=1)`).
  Основной запуск — `random_state=0` у лесов ячеек 48 и 52 и у перемешивания ячейки 47 (`patches-modern.json`),
  шумовой — `random_state=1` там же (`patches-noise.json`). Леса ячейки 44 не засеяны: их результат перезаписывается.
