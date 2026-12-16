import numpy as np, pandas as pd, streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from segmentation import load_rfm, FEATURES, SEED

IDEAS = {
 "Champions": "VIP programme: early access to new items, thank-you perks. Avoid unnecessary discounts.",
 "At Risk": "Win-back: personalised reminder based on past purchases, limited-time offer.",
 "Recent / Promising": "Onboarding: second/third-order incentive and product recommendations.",
 "Lost / Inactive": "Low-cost seasonal e-mail only; stop if there is no response.",
}

@st.cache_resource
def build():
    rfm = load_rfm()[0]
    scaler = StandardScaler().fit(np.log1p(rfm[FEATURES]))
    model = KMeans(4, n_init=10, random_state=SEED).fit(scaler.transform(np.log1p(rfm[FEATURES])))
    saved = pd.read_csv("results/customers.csv", index_col=0)
    names = {int(c): s for c, s in zip(model.labels_, saved.Segment)}
    return scaler, model, names

st.title("Customer Segmentation Assistant")
scaler, model, names = build()
table = pd.read_csv("results/segments.csv", index_col=0)
st.subheader("Segments"); st.dataframe(table)
st.bar_chart(table[["Customer_%", "Revenue_%"]], stack=False)
st.image("results/pca_segments.png")

st.subheader("Which segment is this customer?")
r = st.number_input("Days since last purchase", 1, 400, 30)
f = st.number_input("Number of orders", 1, 250, 3)
m = st.number_input("Total spend (£)", 1.0, 300000.0, 800.0)
x = pd.DataFrame([[r, f, m]], columns=FEATURES)
seg = names[int(model.predict(scaler.transform(np.log1p(x)))[0])]
st.success(f"**{seg}**: {IDEAS[seg]}")
st.caption("Suggestions are hypotheses to A/B test, not proven effects. Do not use segments to treat people unfairly.")

pick = st.selectbox("Export customers of a segment", list(IDEAS))
saved = pd.read_csv("results/customers.csv")
st.download_button("Download CSV", saved[saved.Segment == pick].to_csv(index=False), "segment.csv")
