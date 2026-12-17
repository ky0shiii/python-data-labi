import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
                             f1_score, accuracy_score, confusion_matrix)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from src.config import FEATURES, MODELS, SEED
from src.features import reference
from src.io_utils import save, cell_id
from src.charts import plt, finish, BLUE, GREEN


def split(df):
    df = df.copy()
    df["cell"] = cell_id(df.latitude, df.longitude).astype(int)
    ref = reference(df)
    threshold = float(df.loc[ref, "ghi"].median())
    pool = df.loc[~ref]
    cells = pool.cell.drop_duplicates().sample(frac=.2, random_state=SEED)
    is_test = pool.cell.isin(cells)
    train = pool[~is_test].sample(20000, random_state=SEED)
    test = pool[is_test].sample(5000, random_state=SEED)
    assert set(train.cell).isdisjoint(test.cell)
    return train, test, threshold


def pipeline(x, estimator):
    cols = list(x.columns.drop("event_type"))
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), cols),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["event_type"])])
    return Pipeline([("prep", prep), ("model", estimator)])


def depths(x, y, xt, yt):
    rows = []
    for depth in [1, 2, 4, 8, 16, None]:
        model = pipeline(x, DecisionTreeRegressor(max_depth=depth, random_state=SEED))
        model.fit(x, y)
        rows.append([str(depth or "∞"), mean_absolute_error(y, model.predict(x)),
                     mean_absolute_error(yt, model.predict(xt))])
    fig, ax = plt.subplots()
    for j, name in enumerate(["Обучение", "Тест"]):
        ax.plot([row[0] for row in rows], [r[j + 1] for r in rows], "o-", label=name)
    ax.legend()
    ax.set(title="Влияние глубины дерева", xlabel="Максимальная глубина", ylabel="MAE, ед. карты")
    finish(fig, "depth")
    return rows


def train_task(task, train, test, threshold):
    x = train.drop(columns=["cell", "event_id", "ghi"])
    xt = test[x.columns]
    y, yt = train.ghi, test.ghi
    if task == "regressor":
        estimators = [DummyRegressor(strategy="median"), Ridge(),
                      HistGradientBoostingRegressor(random_state=SEED, early_stopping=False)]
        scoring = "neg_mean_absolute_error"
    else:
        estimators = [DummyClassifier(strategy="most_frequent"), LogisticRegression(max_iter=600),
                      HistGradientBoostingClassifier(random_state=SEED, early_stopping=False)]
        scoring = "f1_macro"
        y, yt = (y > threshold).astype(int), (yt > threshold).astype(int)
    rows = []
    best = -np.inf
    for est in estimators:
        model = pipeline(x, est)
        scores = cross_val_score(model, x, y, groups=train.cell, cv=GroupKFold(5), scoring=scoring)
        model.fit(x, y)
        pred = model.predict(xt)
        if task == "regressor":
            metrics = [mean_absolute_error(yt, pred), root_mean_squared_error(yt, pred), r2_score(yt, pred)]
        else:
            metrics = [f1_score(yt, pred, average="macro"), accuracy_score(yt, pred),
                       confusion_matrix(yt, pred).tolist()]
        rows.append([type(est).__name__, float(abs(scores.mean())), float(scores.std()), *metrics])
        print(rows[-1], flush=True)
        if scores.mean() > best:
            best, winner = scores.mean(), model
            test_score = metrics[0]
    path = MODELS / (task + ".joblib")
    joblib.dump(winner, path, compress=3)
    restored = joblib.load(path)
    assert np.allclose(restored.predict(xt), winner.predict(xt))
    imp = permutation_importance(winner, xt, yt, n_repeats=5, scoring=scoring, random_state=SEED)
    top = []
    for i in np.argsort(imp.importances_mean)[::-1][:10]:
        top.append({"feature": x.columns[i], "importance": float(imp.importances_mean[i])})
    if task == "regressor":
        gain = 1 - test_score / rows[0][3]
    else:
        gain = 1 - (1 - test_score) / (1 - rows[0][3])
    return {"rows": rows, "gain": gain, "top": top}


def run():
    train, test, threshold = split(pd.read_parquet(FEATURES))
    results = {"threshold": threshold, "train": len(train), "test": len(test)}
    for key in ["regressor", "classifier"]:
        results[key] = train_task(key, train, test, threshold)
    x = train.drop(columns=["cell", "event_id", "ghi"])
    results["depths"] = depths(x, train.ghi, test[x.columns], test.ghi)
    selected = max(["regressor", "classifier"], key=lambda key: results[key]["gain"])
    results["selected"] = selected
    print("API", selected)
    for task in ["regressor", "classifier", "importance"]:
        name = task if task != "importance" else selected
        path = MODELS / (task + ".json")
        path.write_text(json.dumps(results[name]["top"], indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task, title in zip(axes, ["regressor", "classifier"], ["Рост MAE", "Падение F1 macro"]):
        top = results[task]["top"][::-1]
        ax.barh([r["feature"] for r in top], [r["importance"] for r in top], color=BLUE)
        ax.set_title(title)
    finish(fig, "importance")
    save("models", results)
    return results


if __name__ == "__main__":
    run()
