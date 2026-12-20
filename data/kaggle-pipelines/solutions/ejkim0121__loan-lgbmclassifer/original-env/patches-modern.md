# Правки ноутбука ejkim0121/loan-lgbmclassifer для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`). В отложенной части нет колонки цели, а в `cs-test.csv` она есть
  (пустая), и ячейка 4 её удаляет — при чтении добавлена пустая `SeriousDlqin2yrs`. Вместо `sampleEntry.csv` таблица
  посылки собирается из колонки `Unnamed: 0` отложенной части (запомнена перед удалением в ячейке 4); посылка в
  `/work/out/`.
- Совместимость: `test.drop([...], 1)` → `axis=1` (pandas 2+ не принимает ось позиционно).
- Seed (решение 01.11 (a)): автор не задаёт `random_state` модели (у LightGBM тогда свои фиксированные seed по
  умолчанию). Запуск автора — `random_state=0`, шумовой — `random_state=1`. Отдельно запущен ноутбук без seed, как
  написан: ROC AUC 0,86602.
- Оба запуска с `OMP_NUM_THREADS=4`, адаптер с `CES_N_JOBS=4`.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
