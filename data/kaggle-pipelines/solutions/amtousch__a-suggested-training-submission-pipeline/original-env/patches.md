# Правки скрипта amtousch/a-suggested-training-submission-pipeline для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: папка автора `../input/` → `/work/`; её собирает `build_inputs.py /work` после `tools/parts.py`:
  `training.csv` — обучающая часть общего разбиения, к которой по `id` возвращён столбец `min_ANNmuon` из
  `training.csv` соревнования (кадр его убирает как столбец только обучающей таблицы, 12.10/12; автор берёт его
  лишь для печатаемой проверочной AUC, строка 81, в модель он не входит); `test.csv` — отложенная часть без цели;
  `check_agreement.csv`, `check_correlation.csv` — файлы соревнования как есть; `evaluation.py` — скрипт
  оценки соревнования. В нашей выгрузке данных его нет; взят из стартового набора организаторов
  (`yandexdataschool/flavours-of-physics-start`, `evaluation.py`, ветка master), копия — `original-env/evaluation.py`.
  Что копия на Kaggle в `../input/` совпадала с ним, не проверено; на посылку он не влияет (проверки KS и CvM
  только пропускают или останавливают скрипт, AUC печатается).
- Вывод: закомментированная запись посылки (строка 145, `#result.to_csv(...)`) → запись в `/work/out/submission.csv`
  (`id`, `prediction`); по 02.11 (d) предсказание теста посчитано, не записан только файл.
- Совместимость, без изменения логики: `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён в
  scikit-learn 0.20); в `evaluation.py` `auc(..., reorder=True)` → `auc(...)` (параметр удалён в 0.22; `roc_curve`
  отдаёт fpr упорядоченным, площадь та же); строка 147 `submissions.ix[pd.pnow('s')]` → `.loc[pd.Period.now('s')]`
  (`.ix` и `pd.pnow` удалены из pandas; строка только ведёт журнал посылок после предсказания).
- Сид автора — `random_state=11` у GradientBoostingClassifier (строка 50); разбиение 90/10 с `random_state=0`
  (строка 34) не тронуто. Шумовой запуск (`patches-noise.json`): то же плюс `random_state=11` → `12`.
- Обе проверки (KS 0,0656 и 0,0679 < 0,09; CvM 0,00099 и 0,00094 < 0,002 на первой и полной подгонке) в запуске
  с сидом автора проходят, скрипт доходит до посылки.

Воспроизведение: `tools/parts.py <slug> W`, `original-env/build_inputs.py W`, `tools/to_script.py original/...py
orig.py original-env/patches.json` (и `patches-noise.json`), `/work/` → `W/`, запуск из `W` с папкой `W/out`.
