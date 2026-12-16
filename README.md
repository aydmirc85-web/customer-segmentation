# Intelligent Customer Segmentation (Topic 3)

**Problem.** A small online retailer sends the same offer to everyone. **Users:** its marketing staff.
**Benefit:** targeted outreach based on how recently, how often and how much customers buy.

## Run
    pip install -r requirements.txt
    python segmentation.py      # creates results/
    streamlit run app.py        # prototype

## Data
UCI Online Retail (CC BY 4.0): https://archive.ics.uci.edu/dataset/352/online+retail
(CSV copy taken from the databricks/Spark-The-Definitive-Guide GitHub repository.)

## Preprocessing
Removed rows without CustomerID, duplicates, cancellations and non-positive quantity/price:
541,909 -> 392,692 rows, 4,338 customers. Features: Recency, Frequency, Monetary (RFM);
log1p, then standardisation. Unsupervised task, so no train/test split; stability is checked across seeds.

## Results
- k = 4: elbow region and actionable groups. k = 2 has a higher silhouette (0.433 vs 0.338) but is too coarse.
- k-means silhouette 0.338 / Davies-Bouldin 1.009; spend-quartile baseline 0.122 / 1.820.
- Mean adjusted Rand index over 10 seeds: 0.964.
- Champions: 16.4% of customers, 64.9% of revenue.

## Limitations and ethics
Moderate silhouette: segments overlap. One year of one mostly UK retailer, including wholesalers;
strong seasonality. Cancelled orders are dropped but their original purchases remain, which can inflate
spend. Offers were not tested. Customer data needs consent and protection; avoid discriminatory targeting.
