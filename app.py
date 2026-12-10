import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hybrid AI Product Recommender", layout="wide")

@st.cache_resource
def load_artifacts():
    with open("recommender_artifacts.pkl", "rb") as f:
        return pickle.load(f)

data = load_artifacts()
products_df = data["products_df"]
train_df = data["train_df"]
user_segments = data["user_segments"]
all_users = data["all_users"]
all_items = data["all_items"]
user_to_idx = data["user_to_idx"]
item_to_idx = data["item_to_idx"]
R_pred_svd = data["R_pred_svd"]
R_pred_content = data["R_pred_content"]
content_sim_matrix = data["content_sim_matrix"]
purchased_train = data["purchased_train"]
eval_df = data["eval_df"]

def row_minmax(mat):
    mn = mat.min(axis=1, keepdims=True)
    mx = mat.max(axis=1, keepdims=True)
    return (mat - mn) / (mx - mn + 1e-9)

st.title("Hybrid Personalized Product Recommendation Engine")
st.caption("Combining Matrix Factorization (SVD) + TF-IDF Content Filtering with Cold-Start Handling")

tab1, tab2, tab3 = st.tabs([
    "1. Personalized User Recommendations",
    "2. Cold-Start New Product Engine",
    "3. Model Evaluation Metrics"
])

with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        selected_user = st.selectbox("Select Customer ID", all_users[:40])
        alpha = st.slider("Hybrid Weight (1.0 = Pure SVD, 0.0 = Pure Content)", 0.0, 1.0, 0.75, 0.05)
        top_k = st.slider("Number of Recommendations (Top-K)", 3, 8, 5)
        st.info(f"**Customer Segment:** {user_segments[selected_user]}")
        
        st.subheader("Past Purchase & Cart History")
        hist = train_df[train_df["user_id"] == selected_user].merge(products_df, on="product_id")
        st.dataframe(hist[["title", "category", "event_type"]].drop_duplicates().head(8), use_container_width=True)

    with col2:
        st.subheader(f"Top-{top_k} Personalized Recommendations for {selected_user}")
        u_idx = user_to_idx[selected_user]
        svd_norm = row_minmax(R_pred_svd)[u_idx]
        cnt_norm = row_minmax(R_pred_content)[u_idx]
        final_scores = alpha * svd_norm + (1 - alpha) * cnt_norm
        
        bought = purchased_train.get(selected_user, set())
        ranked = np.argsort(-final_scores)
        
        rec_rows = []
        for idx in ranked:
            pid = all_items[idx]
            if pid not in bought:
                prod = products_df.iloc[idx]
                rec_rows.append({
                    "Rank": len(rec_rows) + 1,
                    "Product ID": pid,
                    "Product Name": prod["title"],
                    "Category": prod["category"],
                    "Hybrid Score": round(float(final_scores[idx]), 3),
                    "SVD Score": round(float(svd_norm[idx]), 3),
                    "Content Score": round(float(cnt_norm[idx]), 3)
                })
            if len(rec_rows) == top_k:
                break
        st.dataframe(pd.DataFrame(rec_rows), use_container_width=True)

with tab2:
    st.subheader("Cold-Start Item Matching (Zero Interaction History)")
    st.write("Select a newly launched product (e.g., P023 or P024) to find its closest existing catalog matches via TF-IDF Cosine Similarity:")
    selected_prod = st.selectbox(
        "Select Product",
        products_df["product_id"] + " - " + products_df["title"],
        index=len(products_df) - 2
    )
    pid = selected_prod.split(" - ")[0]
    p_idx = item_to_idx[pid]
    sims = content_sim_matrix[p_idx]
    top_sim_idx = [i for i in np.argsort(-sims) if i != p_idx][:5]
    
    sim_rows = []
    for idx in top_sim_idx:
        sim_rows.append({
            "Similar Product": products_df.loc[idx, "title"],
            "Category": products_df.loc[idx, "category"],
            "Cosine Similarity": round(float(sims[idx]), 3)
        })
    st.dataframe(pd.DataFrame(sim_rows), use_container_width=True)

with tab3:
    st.subheader("Time-Based Offline Validation Results (Days 71-90)")
    st.dataframe(eval_df, use_container_width=True)
    st.image("recommender_evaluation_dashboard.png", caption="Ranking Performance & Segment Personalization Analysis")