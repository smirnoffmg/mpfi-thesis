"""Model families in the 150 pilot notebooks (pilot.csv, _mpfi/*/main.py).

Run from ~/my/mpfi: uv run python -I <this file>. Superseded by frame.py.
"""
import ast, csv, re, warnings
from collections import Counter
from pathlib import Path
from mpfi.dataflow import flow_components

warnings.filterwarnings("ignore")
root = Path(__file__).resolve().parents[2] / "dataset/kaggle_solutions"
pilot = {r["ref"].replace("/", "__"): r["competition"] for r in csv.DictReader((root / "pilot.csv").open())}

FAMILIES = [
    ("LightGBM", r"^(LGBM\w*|lgb\.train|lightgbm\.train|lgb\.cv)$"),
    ("XGBoost", r"^(XGB\w*|xgb\.train|xgboost\.train|xgb\.cv)$"),
    ("CatBoost", r"^(CatBoost\w*|catboost\.train)$"),
    ("RandomForest/ExtraTrees", r"^(RandomForest\w+|ExtraTrees\w+)$"),
    ("sklearn GBM", r"^(GradientBoosting\w+|HistGradientBoosting\w+|AdaBoost\w+)$"),
    ("Линейные", r"^(LinearRegression|LogisticRegression\w*|Ridge\w*|Lasso\w*|ElasticNet\w*|SGD\w+|BayesianRidge|Lars\w*|FTRL|FM_FTRL|HuberRegressor|LinearSVC|LinearSVR)$"),
    ("Нейросети", r"^(Sequential|Model|MLP\w+|KerasClassifier|KerasRegressor)$"),
    ("Деревья (одно)", r"^DecisionTree\w+$"),
    ("kNN", r"^KNeighbors\w+$"),
    ("SVM", r"^(SVC|SVR|NuSVC|NuSVR)$"),
    ("Наивный Байес", r"^\w*NB$"),
    ("Ансамбли sklearn", r"^(Voting\w+|Stacking\w+|Bagging\w+)$"),
    ("H2O/AutoML", r"^(H2O\w+)$"),
]

def name_of(f):
    if isinstance(f, ast.Name): return f.id
    if isinstance(f, ast.Attribute):
        base = name_of(f.value)
        return f"{base}.{f.attr}" if base else f.attr
    return None

def family(call_name):
    for fam, pat in FAMILIES:
        last = call_name.rsplit(".", 1)[-1]
        if re.match(pat, call_name) or re.match(pat, last):
            return fam
    return None

anywhere, final, per_comp = Counter(), Counter(), {}
unresolved = []
n = 0
for d in sorted(root.glob("_mpfi/*/main.py")):
    slug = d.parent.name
    if slug not in pilot: continue
    n += 1
    src = d.read_text(errors="replace")
    try: tree = ast.parse(src)
    except SyntaxError: unresolved.append((slug, "parse")); continue
    fams, ctor = set(), {}
    assigns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and (cn := name_of(node.func)) and (fam := family(cn)):
            fams.add(fam)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cn = name_of(node.value.func)
            for t in node.targets:
                if isinstance(t, ast.Name) and cn: assigns.append((node.lineno, t.id, cn))
    anywhere.update(fams)
    per_comp.setdefault(pilot[slug], Counter()).update(fams)
    line = flow_components(src).sink_line
    if line is None: final["(нет итогового fit)"] += 1; continue
    fam = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node, "lineno", None) == line:
            cn = name_of(node.func) or ""
            fam = family(cn)
            if fam: break
            if isinstance(node.func, ast.Attribute):
                recv = node.func.value
                if isinstance(recv, ast.Call):
                    fam = family(name_of(recv.func) or "")
                elif isinstance(recv, ast.Name):
                    prev = [c for l, t, c in assigns if t == recv.id]
                    before = [c for l, t, c in assigns if t == recv.id and l <= line]
                    for c in reversed(before or prev):
                        if (fam := family(c)): break
            if fam: break
    if fam is None: unresolved.append((slug, line))
    final[fam or "(не определено)"] += 1

print("notebooks:", n)
print("\nвстречается в ноутбуке (доля ноутбуков):")
for k, v in anywhere.most_common(): print(f"  {k:26} {v:3}  {v/n:.0%}")
print("\nитоговая модель (последний fit):")
for k, v in final.most_common(): print(f"  {k:26} {v:3}  {v/n:.0%}")
print("\nпо соревнованиям (топ-3, встречается):")
for c, cnt in sorted(per_comp.items()): print(f"  {c}: {dict(cnt.most_common(3))}")
print("\nunresolved:", unresolved)
