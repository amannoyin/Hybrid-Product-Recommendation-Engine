import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. E-COMMERCE CATALOG & TIME-STAMPED EVENTS
# ==========================================
np.random.seed(42)

catalog_data = [
    ("P001", "Wireless Mechanical Keyboard RGB", "Electronics", "keyboard mechanical wireless gaming rgb tactile"),
    ("P002", "Ergonomic Vertical Wireless Mouse", "Electronics", "mouse wireless ergonomic office comfort usb"),
    ("P003", "27-inch 4K IPS Monitor", "Electronics", "monitor 4k ips display usb-c office gaming"),
    ("P004", "USB-C Multiport Hub Adapter", "Electronics", "usb-c hub hdmi adapter laptop macbook"),
    ("P005", "Noise Cancelling Over-Ear Headphones", "Electronics", "headphones wireless anc bluetooth audio studio"),
    ("P006", "Laptop Cooling Pad Dual Fan", "Electronics", "laptop cooling stand fan gaming ergonomic"),
    ("P007", "Whey Protein Isolate 2kg Chocolate", "Fitness", "protein whey nutrition gym muscle recovery"),
    ("P008", "Adjustable Dumbbell Set 24kg", "Fitness", "dumbbell weights home gym strength training"),
    ("P009", "Non-Slip TPE Yoga Mat 6mm", "Fitness", "yoga mat exercise fitness pilates workout"),
    ("P010", "Resistance Bands Heavy Duty Set", "Fitness", "resistance bands workout gym mobility fitness"),
    ("P011", "Insulated Stainless Steel Shaker Bottle", "Fitness", "shaker bottle steel gym hydration protein"),
    ("P012", "Smart Fitness Tracker Watch", "Fitness", "smartwatch fitness heart rate sleep tracker"),
    ("P013", "Specialty Arabica Whole Bean Coffee 500g", "Home & Kitchen", "coffee beans arabica roast espresso morning"),
    ("P014", "Electric Gooseneck Pour-Over Kettle", "Home & Kitchen", "kettle electric pour over coffee temperature"),
    ("P015", "Ceramic Burr Manual Coffee Grinder", "Home & Kitchen", "coffee grinder burr manual espresso brew"),
    ("P016", "Double-Walled Borosilicate Glass Mugs", "Home & Kitchen", "glass mugs coffee tea insulated kitchen"),
    ("P017", "Air Fryer Digital 5.5L Stainless", "Home & Kitchen", "air fryer kitchen cooking healthy digital"),
    ("P018", "Cast Iron Skillet Pre-Seasoned 12-inch", "Home & Kitchen", "cast iron skillet pan cooking kitchen"),
    ("P019", "Designing Data-Intensive Applications Book", "Books", "book software engineering distributed systems data"),
    ("P020", "Introduction to Algorithms CLRS Book", "Books", "book algorithms computer science data structures"),
    ("P021", "Clean Code Agile Craftsmanship Book", "Books", "book programming software clean code developer"),
    ("P022", "Deep Learning Foundations Book", "Books", "book machine learning neural networks ai math"),
    # Cold-Start Brand New Arrivals (0 historical interactions)
    ("P023", "Compact 75% Low-Profile Mechanical Keyboard", "Electronics", "keyboard mechanical wireless compact ergonomic"),
    ("P024", "Creatine Monohydrate Micronized 300g", "Fitness", "creatine nutrition gym strength recovery protein"),
]

products_df = pd.DataFrame(catalog_data, columns=["product_id", "title", "category", "tags"])

n_users = 300
segments = ["Tech & Coding", "Fitness Enthusiast", "Home Chef & Coffee", "Hybrid Tech-Fitness"]
user_segments = {f"U{1000+i}": segments[i % 4] for i in range(n_users)}

segment_affinities = {
    "Tech & Coding": ["P001", "P002", "P003", "P004", "P005", "P006", "P019", "P020", "P021", "P022"],
    "Fitness Enthusiast": ["P007", "P008", "P009", "P010", "P011", "P012"],
    "Home Chef & Coffee": ["P013", "P014", "P015", "P016", "P017", "P018"],
    "Hybrid Tech-Fitness": ["P001", "P005", "P007", "P011", "P012", "P013", "P022"]
}

event_weights = {"view": 1.0, "cart": 2.5, "purchase": 5.0}
interactions = []

for uid, seg in user_segments.items():
    preferred = segment_affinities[seg]
    n_events = np.random.randint(18, 33)
    for _ in range(n_events):
        day = np.random.randint(1, 91)
        if np.random.rand() < 0.82:
            pid = np.random.choice(preferred)
        else:
            pid = np.random.choice(products_df["product_id"].iloc[:-2])
        event_type = np.random.choice(["view", "cart", "purchase"], p=[0.55, 0.25, 0.20])
        interactions.append((uid, pid, event_type, event_weights[event_type], day))

events_df = pd.DataFrame(interactions, columns=["user_id", "product_id", "event_type", "weight", "day"])

# ==========================================
# 2. CHRONOLOGICAL TRAIN / TEST SPLIT
# ==========================================
SPLIT_DAY = 70
train_df = events_df[events_df["day"] <= SPLIT_DAY].copy()
test_df = events_df[(events_df["day"] > SPLIT_DAY) & (events_df["event_type"] == "purchase")].copy()

print(f"Total Events: {len(events_df)} | Train (Days 1-{SPLIT_DAY}): {len(train_df)} | Test Purchases (Days {SPLIT_DAY+1}-90): {len(test_df)}")

train_agg = train_df.groupby(["user_id", "product_id"])["weight"].sum().reset_index()

all_users = sorted(user_segments.keys())
all_items = list(products_df["product_id"])
user_to_idx = {u: i for i, u in enumerate(all_users)}
item_to_idx = {p: i for i, p in enumerate(all_items)}

R = np.zeros((len(all_users), len(all_items)))
for row in train_agg.itertuples():
    R[user_to_idx[row.user_id], item_to_idx[row.product_id]] = np.log1p(row.weight)

purchased_train = train_df[train_df["event_type"] == "purchase"].groupby("user_id")["product_id"].apply(set).to_dict()

# ==========================================
# 3. MODEL 1: POPULARITY BASELINE
# ==========================================
item_popularity = R.sum(axis=0)
popular_rank_indices = np.argsort(-item_popularity)

def recommend_popularity(user_id, k=5):
    already_bought = purchased_train.get(user_id, set())
    recs = []
    for idx in popular_rank_indices:
        pid = all_items[idx]
        if pid not in already_bought:
            recs.append(pid)
        if len(recs) == k:
            break
    return recs

# ==========================================
# 4. MODEL 2: COLLABORATIVE FILTERING (SVD)
# ==========================================
user_means = np.true_divide(R.sum(axis=1), (R != 0).sum(axis=1) + 1e-9)
R_centered = R - user_means[:, np.newaxis] * (R != 0)
U, sigma, Vt = svds(csr_matrix(R_centered), k=8)
Sigma = np.diag(sigma)
R_pred_svd = np.dot(np.dot(U, Sigma), Vt) + user_means[:, np.newaxis]

# ==========================================
# 5. MODEL 3: CONTENT-BASED FILTERING (TF-IDF)
# ==========================================
products_df["text_soup"] = products_df["title"] + " " + products_df["category"] + " " + products_df["tags"]
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(products_df["text_soup"])
content_sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

R_norm = R / (R.sum(axis=1, keepdims=True) + 1e-9)
R_pred_content = np.dot(R_norm, content_sim_matrix)

# ==========================================
# 6. HYBRID BLEND (SVD + CONTENT)
# ==========================================
def row_minmax(mat):
    mn = mat.min(axis=1, keepdims=True)
    mx = mat.max(axis=1, keepdims=True)
    return (mat - mn) / (mx - mn + 1e-9)

def recommend_hybrid(user_id, k=5, alpha=0.75):
    u_idx = user_to_idx[user_id]
    scores = alpha * row_minmax(R_pred_svd)[u_idx] + (1 - alpha) * row_minmax(R_pred_content)[u_idx]
    already_bought = purchased_train.get(user_id, set())
    ranked_indices = np.argsort(-scores)
    recs = []
    for idx in ranked_indices:
        pid = all_items[idx]
        if pid not in already_bought:
            recs.append((pid, float(scores[idx])))
        if len(recs) == k:
            break
    return recs

# ==========================================
# 7. RANKING EVALUATION: PRECISION@K, RECALL@K, NDCG@K
# ==========================================
test_ground_truth = test_df.groupby("user_id")["product_id"].apply(set).to_dict()

def evaluate_recommender(rec_fn, k=5):
    precisions, recalls, ndcgs = [], [], []
    for uid, actual_items in test_ground_truth.items():
        if not actual_items:
            continue
        predicted_items = rec_fn(uid, k)
        hits = [1 if p in actual_items else 0 for p in predicted_items]
        prec = sum(hits) / k
        rec = sum(hits) / len(actual_items)
        dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(actual_items), k)))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        ndcgs.append(ndcg)
    return {
        f"Precision@{k}": round(float(np.mean(precisions)), 4),
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4)
    }

eval_results = []
for model_name, fn in [
    ("1. Popularity Baseline", lambda u, k: recommend_popularity(u, k)),
    ("2. Content-Based (TF-IDF)", lambda u, k: [x[0] for x in recommend_hybrid(u, k, alpha=0.0)]),
    ("3. Collaborative SVD", lambda u, k: [x[0] for x in recommend_hybrid(u, k, alpha=1.0)]),
    ("4. Hybrid (SVD + Content)", lambda u, k: [x[0] for x in recommend_hybrid(u, k, alpha=0.75)]),
]:
    metrics = evaluate_recommender(fn, k=5)
    metrics["Model"] = model_name
    eval_results.append(metrics)

eval_df = pd.DataFrame(eval_results)[["Model", "Precision@5", "Recall@5", "NDCG@5"]]
print("\n=== TIME-BASED RANKING EVALUATION (DAYS 71-90 UNSEEN PURCHASES) ===")
print(eval_df.to_string(index=False))

# ==========================================
# 8. COLD-START DEMONSTRATION
# ==========================================
print("\n=== COLD-START FALLBACK DEMO (NEW ARRIVAL P023) ===")
new_pid = "P023"
new_idx = item_to_idx[new_pid]
sim_scores = content_sim_matrix[new_idx]
similar_indices = [i for i in np.argsort(-sim_scores) if i != new_idx][:3]
print(f"New Product: {products_df.loc[new_idx, 'title']} ({new_pid})")
for idx in similar_indices:
    print(f"  - Matched Existing Item: {products_df.loc[idx, 'title']} (Cosine Sim = {sim_scores[idx]:.3f})")

# ==========================================
# 9. EVALUATION DASHBOARD & ARTIFACT EXPORT
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

x = np.arange(len(eval_df))
width = 0.25
axes[0].bar(x - width, eval_df["Precision@5"], width, label="Precision@5", color="#2B5B84")
axes[0].bar(x, eval_df["Recall@5"], width, label="Recall@5", color="#1E824C")
axes[0].bar(x + width, eval_df["NDCG@5"], width, label="NDCG@5", color="#D97724")
axes[0].set_xticks(x)
axes[0].set_xticklabels(["Popularity", "Content\n(TF-IDF)", "Collaborative\n(SVD)", "Hybrid\n(SVD+TFIDF)"])
axes[0].set_title("A. Offline Time-Split Ranking Performance (K=5)")
axes[0].set_ylabel("Score")
axes[0].legend()

seg_cat_counts = {}
for seg in segments:
    seg_users = [u for u, s in user_segments.items() if s == seg][:25]
    cats = []
    for u in seg_users:
        for pid, _ in recommend_hybrid(u, k=5):
            cat = products_df.loc[products_df["product_id"] == pid, "category"].values[0]
            cats.append(cat)
    seg_cat_counts[seg] = pd.Series(cats).value_counts(normalize=True) * 100

seg_dist_df = pd.DataFrame(seg_cat_counts).fillna(0).T
seg_dist_df.plot(kind="bar", stacked=True, ax=axes[1], color=["#2B5B84", "#1E824C", "#D97724", "#8E44AD"])
axes[1].set_title("B. Recommended Category Mix by User Segment")
axes[1].set_ylabel("Share of Top-5 Recommendations (%)")
axes[1].set_xticklabels(segments, rotation=15, ha="right")
axes[1].legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig("recommender_evaluation_dashboard.png", dpi=200)

artifacts = {
    "products_df": products_df,
    "train_df": train_df,
    "user_segments": user_segments,
    "all_users": all_users,
    "all_items": all_items,
    "user_to_idx": user_to_idx,
    "item_to_idx": item_to_idx,
    "R_pred_svd": R_pred_svd,
    "R_pred_content": R_pred_content,
    "content_sim_matrix": content_sim_matrix,
    "purchased_train": purchased_train,
    "eval_df": eval_df
}
with open("recommender_artifacts.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("\nSaved 'recommender_evaluation_dashboard.png' and 'recommender_artifacts.pkl' successfully.")