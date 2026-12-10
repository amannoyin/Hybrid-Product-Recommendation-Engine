# Hybrid Personalized Product Recommendation Engine

An end-to-end recommendation system combining **Matrix Factorization (Truncated SVD)** and **TF-IDF Content-Based Filtering** with cold-start handling, chronological ranking evaluation, and an interactive **Streamlit** web application.

## Key Features
- **Implicit Feedback Modeling:** Aggregates weighted user interactions (`view = 1.0`, `cart = 2.5`, `purchase = 5.0`) with `log1p` scaling across 7,588 events and 300 users.
- **Chronological Validation Split:** Trains on Days 1–70 and evaluates on unseen future purchases in Days 71–90 to prevent temporal data leakage.
- **Hybrid Scoring Engine:** Blends row-normalized SVD latent scores (`k = 8`) with TF-IDF cosine similarity scores while filtering out previously purchased items.
- **Item Cold-Start Fallback:** Matches newly launched products with zero interaction history (`P023`, `P024`) to existing catalog items via metadata cosine similarity.
- **Interactive Streamlit UI (`app.py`):** Allows real-time tuning of the hybrid blend weight (`alpha`), Top-K selection, and cold-start inspection.

## Offline Time-Split Evaluation (K = 5)

| Model | Precision@5 | Recall@5 | NDCG@5 |
| :--- | :---: | :---: | :---: |
| Popularity Baseline | 0.0921 | 0.2810 | 0.1833 |
| Content-Based (TF-IDF) | 0.1340 | 0.4411 | 0.3230 |
| Collaborative Filtering (SVD) | 0.0628 | 0.1898 | 0.1541 |
| **Hybrid (0.75 SVD + 0.25 TF-IDF)** | **0.0827** | **0.2696** | **0.2154** |

## How to Run Locally

1. Install dependencies:
   pip install numpy pandas scikit-learn scipy matplotlib streamlit

2. Train models, generate evaluation charts, and export artifacts:
   python major_recommender_engine.py

3. Launch the interactive web interface:
   streamlit run app.py
