# Правки для запуска оригинала в окружении адаптера (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
wordbatch 1.3.0 из `vendor/`). Сверх правок ввода-вывода (`patches.md`):

- `fillna(..., inplace=True)` на колонке заменён присваиванием (в pandas 3 при copy-on-write `inplace` на колонке
  таблицу не меняет);
- `get_dummies(sparse=True).values` → `sparse=False` с `astype(float)` (pandas 3 не собирает разреженную таблицу из
  категории и целой колонки; числа те же);
- `early_stopping_rounds`, `verbose_eval` → callbacks LightGBM 4. Автор следит только за обучающей выборкой; LightGBM
  4.7 в этом случае отключает раннюю остановку с предупреждением («Only training set found, disabling early
  stopping»), идут все 6000 раундов.

wordbatch: автор — сам автор wordbatch, у него сборка тех времён (строки 17–19). Взят wordbatch 1.3.0 с PyPI
(сентябрь 2017, до соревнования; в 1.4 другой API и AVX2-код, на arm64 не собирается). Чтобы он собрался на
Python 3.12 и numpy 2: в `.pyx` директива `language_level=2` (Cython 3; файлы используют `print` как оператор), в
`setup.py` сняты `-fopenmp` (в Apple clang нет OpenMP; `prange` в FM_FTRL идёт в одном потоке), добавлен
`pyproject.toml` с зависимостями сборки. Логика библиотеки не менялась. Тот же пакет стоит в окружении адаптера.

`procs=8` WordBatch оставлен как у автора (multiprocessing); адаптер берёт последовательный метод — матрица та же
(совпадение предсказаний до округления float это подтверждает).
