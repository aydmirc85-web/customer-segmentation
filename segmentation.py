"""Customer segmentation: RFM features + k-means on the UCI Online Retail data."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["Recency", "Frequency", "Monetary"]

def load_rfm(path="data/online_retail.csv.gz"):
    df = pd.read_csv(path, encoding="latin1")
    raw = len(df)
    df = df.dropna(subset=["CustomerID"]).drop_duplicates()
    df = df[~df.InvoiceNo.astype(str).str.startswith("C")]          # cancellations
    df = df[(df.Quantity > 0) & (df.UnitPrice > 0)].copy()
    df["InvoiceDate"] = pd.to_datetime(df.InvoiceDate, format="%m/%d/%Y %H:%M")
    df["Total"] = df.Quantity * df.UnitPrice
    now = df.InvoiceDate.max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (now - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Total", "sum"))
    return rfm, raw, len(df)

def main():
    rfm, raw, clean = load_rfm()
    X = StandardScaler().fit_transform(np.log1p(rfm[FEATURES]))     # reduce skew, equal scale

    rows = []
    for k in range(2, 11):
        m = KMeans(k, n_init=10, random_state=SEED).fit(X)
        rows.append((k, m.inertia_, silhouette_score(X, m.labels_), davies_bouldin_score(X, m.labels_)))
    ks = pd.DataFrame(rows, columns=["k", "inertia", "silhouette", "davies_bouldin"])
    ks.to_csv("results/k_selection.csv", index=False)

    # k=4: elbow region, and four groups are actionable (k=2 has the top silhouette but is too coarse)
    K = 4
    model = KMeans(K, n_init=10, random_state=SEED).fit(X)
    rfm["Cluster"] = model.labels_

    # Name clusters by their value rank (recent, frequent, high spend = best)
    centers = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
    order = (centers.Frequency + centers.Monetary - centers.Recency).sort_values(ascending=False).index
    names = dict(zip(order[[0, -1]], ["Champions", "Lost / Inactive"]))
    middle = list(order[1:-1])
    recent = centers.loc[middle, "Recency"].idxmin()
    names[recent] = "Recent / Promising"
    names[[c for c in middle if c != recent][0]] = "At Risk"
    rfm["Segment"] = rfm.Cluster.map(names)

    # Baseline: simple rule, 4 equal groups by total spend
    base = pd.qcut(rfm.Monetary, K, labels=False)
    comp = pd.DataFrame(
        [("k-means (RFM)", silhouette_score(X, model.labels_), davies_bouldin_score(X, model.labels_)),
         ("Baseline: spend quartiles", silhouette_score(X, base), davies_bouldin_score(X, base))],
        columns=["method", "silhouette", "davies_bouldin"])
    comp.to_csv("results/comparison.csv", index=False)
    stability = [adjusted_rand_score(model.labels_, KMeans(K, n_init=10, random_state=s).fit_predict(X))
                 for s in range(10)]

    summary = rfm.groupby("Segment").agg(Customers=("Recency", "size"), Recency=("Recency", "median"),
        Frequency=("Frequency", "median"), Monetary=("Monetary", "median"), Revenue=("Monetary", "sum"))
    summary["Customer_%"] = 100 * summary.Customers / summary.Customers.sum()
    summary["Revenue_%"] = 100 * summary.Revenue / summary.Revenue.sum()
    summary = summary.sort_values("Revenue", ascending=False).round(1)
    summary.to_csv("results/segments.csv")
    rfm.to_csv("results/customers.csv")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ks.k, ks.inertia, "o-"); ax[0].set(title="Elbow", xlabel="k", ylabel="Inertia")
    ax[1].plot(ks.k, ks.silhouette, "o-"); ax[1].set(title="Silhouette", xlabel="k")
    for a in ax: a.axvline(K, ls="--", c="gray")
    fig.tight_layout(); fig.savefig("results/k_selection.png", dpi=160)

    pca = PCA(2, random_state=SEED); P = pca.fit_transform(X)
    fig, a = plt.subplots(figsize=(8, 4.8))
    for s in summary.index:
        mask = (rfm.Segment == s).values
        a.scatter(P[mask, 0], P[mask, 1], s=8, alpha=.5, label=s)
    a.set(title=f"Segments in PCA space ({pca.explained_variance_ratio_.sum():.0%} variance)",
          xlabel="PC1", ylabel="PC2"); a.legend()
    fig.tight_layout(); fig.savefig("results/pca_segments.png", dpi=160)

    print(f"rows {raw} -> {clean}; customers {len(rfm)}; mean ARI over seeds {np.mean(stability):.3f}")
    print(ks.round(3).to_string(index=False)); print(comp.round(3).to_string(index=False)); print(summary.to_string())

if __name__ == "__main__":
    main()
