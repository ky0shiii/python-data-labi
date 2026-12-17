import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from src.config import FEATURES, RESULTS, SEED
from src.charts import plt, finish, BLUE, ORANGE
from src.io_utils import save


def silhouette(x, labels):
    return float(silhouette_score(x, labels, sample_size=3000, random_state=SEED))


def run():
    df = pd.read_parquet(FEATURES).sample(20000, random_state=SEED).reset_index(drop=True)
    # Тип события, его агрегаты и GHI исключены из кластеризации.
    cols = ["latitude", "longitude", "wind_speed_100m", "month", "chars",
            "entities", "has_hail", "has_trees", "has_water", "has_power"]
    x = StandardScaler().fit_transform(df[cols])
    rows = []
    fits = {}
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x)
        fits[k] = model
        rows.append([k, float(model.inertia_), silhouette(x, model.labels_)])
    print(rows, flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for j, name in enumerate(["Инерция", "Силуэт"]):
        axes[j].plot(range(2, 11), [r[j + 1] for r in rows], "o-", color=BLUE)
        axes[j].set(xlabel="Число кластеров k", title=name)
    finish(fig, "elbow")
    # Радиус берём по расстоянию до десятой ближайшей записи.
    nn = NearestNeighbors(n_neighbors=10).fit(x)
    distances = nn.kneighbors(x)[0][:, -1]
    eps = float(np.quantile(distances, .82))
    labels = DBSCAN(eps=eps, min_samples=10).fit_predict(x)
    mask = labels != -1
    n_clusters = int(np.unique(labels[mask]).size)
    score = silhouette(x[mask], labels[mask]) if n_clusters >= 2 else None
    db = [eps, n_clusters, score, float(1 - mask.mean())]
    print("DBSCAN", db, flush=True)
    k = max(rows, key=lambda row: row[2])[0]
    model = fits[k]
    pca = PCA(n_components=2)
    xy = pca.fit_transform(x)
    share = float(pca.explained_variance_ratio_.sum() * 100)
    fig, ax = plt.subplots()
    profiles = []
    for i, center in enumerate(model.cluster_centers_):
        mask = model.labels_ == i
        ax.scatter(xy[mask, 0], xy[mask, 1], s=3, alpha=.4, label=str(i))
        top = np.argsort(abs(center))[::-1][:4]
        nearest = np.argsort(np.linalg.norm(x - center, axis=1))[:3]
        profiles.append([i, float(mask.mean() * 100), {cols[j]: float(center[j]) for j in top},
                         float(df.loc[mask, "ghi"].median()), df.event_id.iloc[nearest].tolist()])
    ax.legend(ncol=2, markerscale=3)
    ax.set(title=f"Две компоненты PCA объясняют {share:.1f}% дисперсии",
           xlabel="Первая компонента", ylabel="Вторая компонента")
    finish(fig, "pca")
    pd.crosstab(model.labels_, df.event_type).to_csv(RESULTS / "cross.csv")
    result = {"kmeans": rows, "dbscan": db, "k": k, "share": share, "profiles": profiles}
    save("clusters", result)
    return result


if __name__ == "__main__":
    run()
