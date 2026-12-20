import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])

def patches(np_seed, shift):
    rep = [
        ["import seaborn as sns\nimport matplotlib.pyplot as plt\n\nsns.set(font_scale=2.2)\nplt.style.use('seaborn')\n", ""],
        ["warnings.filterwarnings('ignore')\nimport time",
         f"warnings.filterwarnings('ignore')\nimport time\nnp.random.seed({np_seed})  # 01.11 (a): the author's global numpy draws (params, fold shuffles) seeded"],
        ["import featuretools as ft\n", ""],
        ["import pandas as pd\n", "import pandas as pd\npd.set_option('future.infer_string', False)  # pandas 3: strings as object, as the author's pandas read them\n"],
        ["df_train['edjef'] = np.max(df_train[['edjefa','edjefe']], axis=1)\ndf_test['edjef'] = np.max(df_test[['edjefa','edjefe']], axis=1)\n\n# fix some",
         "df_train['edjef'] = df_train[['edjefa','edjefe']].max(axis=1, numeric_only=True)  # pandas 2+: old pandas dropped the object columns\ndf_test['edjef'] = df_test[['edjefa','edjefe']].max(axis=1, numeric_only=True)\n\n# fix some"],
        ["pd.read_csv('../input/train.csv')", "pd.read_csv('/work/train_part.csv')"],
        ["pd.read_csv('../input/test.csv')", "pd.read_csv('/work/test_part.csv')"],
        ["submission.to_csv('submission_with_new_feature_set.csv', index = False)",
         "submission.to_csv('/work/out/submission_with_new_feature_set.csv', index = False)"],
        ["submission.to_csv('submission_shap_randomized_search.csv', index = False)",
         "submission.to_csv('/work/out/submission_shap_randomized_search.csv', index = False)"],
        ["params['seed']  =1989", "params['seed']  =1989\n    params['num_threads'] = 4  # thread cap"],
    ]
    rep += [
        ["    kfold = 5\n", "    clf.set_params(n_jobs=4)  # thread cap\n    kfold = 5\n"],
        ["    kfold = 10\n", "    clf.set_params(n_jobs=4)  # thread cap\n    kfold = 10\n"],
    ]
    if shift:
        rep += [
            ["temp_shap_df = extract_good_features_using_shap_LGB(params, SEED)",
             f"temp_shap_df = extract_good_features_using_shap_LGB(params, SEED + {shift})  # noise run"],
            ["predicts_result, feat_importance_df = LGB_OOF(params, new_categorical_feats, N_Folds, SEED=1989)",
             f"predicts_result, feat_importance_df = LGB_OOF(params, new_categorical_feats, N_Folds, SEED={1989 + shift})  # noise run"],
            ["predicts_result, feat_importance_df = LGB_OOF(optimized_param, new_categorical_feats, N_Folds, SEED=1989)",
             f"predicts_result, feat_importance_df = LGB_OOF(optimized_param, new_categorical_feats, N_Folds, SEED={1989 + shift})  # noise run"],
        ]
        k = next(i for i, r in enumerate(rep) if r[0] == "params['seed']  =1989")
        rep[k] = ["params['seed']  =1989", f"params['seed']  ={1989 + shift}  # noise run\n    params['num_threads'] = 4  # thread cap"]
    rep += [
        ["categorical_feature=categorical_feats,\n                early_stopping_rounds=500, verbose=500)",
         "categorical_feature=categorical_feats,\n                callbacks=[lgb.early_stopping(500), lgb.log_evaluation(500)])  # LightGBM 4: fit takes callbacks"],
        ["categorical_feature=new_categorical_feats,\n                early_stopping_rounds=500, verbose=500)",
         "categorical_feature=new_categorical_feats,\n                callbacks=[lgb.early_stopping(500), lgb.log_evaluation(500)])  # LightGBM 4: fit takes callbacks"],
    ]
    shap_old = "  # LightGBM 4: fit takes callbacks\n        shap_values = shap.TreeExplainer(clf.booster_).shap_values(X_train)\n"
    shap_new = shap_old + "        shap_values = np.moveaxis(np.asarray(shap_values), -1, 0) if np.ndim(shap_values) == 3 else shap_values  # shap 0.45+: (rows, features, classes); 2018 shap: a list per class\n"
    for cf in ("categorical_feature=categorical_feats", "categorical_feature=new_categorical_feats"):
        head = cf + ",\n                callbacks=[lgb.early_stopping(500), lgb.log_evaluation(500)])"
        rep.append([head + shap_old, head + shap_new])
    rep += [
        ["    pred_labels = predictions.reshape(",
         "    if predictions.ndim == 2:  # LightGBM 4 hands (n, classes); 2018 LightGBM a class-major 1-D array\n        predictions = predictions.T.reshape(-1)\n    pred_labels = predictions.reshape("],
    ]
    for v in ("rez_esc", "SQBmeaned", "meaneduc", "v18q1", "v2a1"):
        for d in ("df_train", "df_test"):
            rep.append([f"{d}['{v}'].fillna(0, inplace=True)", f"{d}['{v}'] = {d}['{v}'].fillna(0)  # pandas 3 CoW: chained inplace is a no-op"])
    block = ("for col in new_feats:\n    df_train[col].replace([np.inf], np.nan, inplace=True)\n    df_train[col].fillna(0, inplace=True)\n    \n"
             "    df_test[col].replace([np.inf], np.nan, inplace=True)\n    df_test[col].fillna(0, inplace=True)")
    fixed = ("for col in new_feats:  # pandas 3 CoW: chained inplace is a no-op\n    df_train[col] = df_train[col].replace([np.inf], np.nan)\n    df_train[col] = df_train[col].fillna(0)\n    \n"
             "    df_test[col] = df_test[col].replace([np.inf], np.nan)\n    df_test[col] = df_test[col].fillna(0)")
    for v, sep in (("v2a1", "\n\n# --- cell 76\n"), ("rooms", "\n\n"), ("bedrooms", "\n\n"), ("v18q1", "\n\n"), ("qmobilephone", "\n\n"), ("rez_esc", "\n\n")):
        head = f"df_test[new_col_name] = df_test['{v}'] / df_test[col]"
        rep.append([head + sep + block, head + sep + fixed])
    for d in ("train", "test"):
        rep.append([f"{d}['dependency'].replace(np.inf, 0, inplace=True)", f"{d}['dependency'] = {d}['dependency'].replace(np.inf, 0)  # pandas 3 CoW: chained inplace is a no-op"])
    return {"skip_cells": [29, 154], "replace": rep}

for name, np_seed, shift in (("patches.json", 1989, 0), ("patches-noise.json", 11989, 10000)):
    (out_dir / name).write_text(json.dumps(patches(np_seed, shift), indent=1, ensure_ascii=False) + "\n")
