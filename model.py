import numpy as np
import pandas as pd
from pathlib import Path

class MFRecommender:
    def __init__(self, n_users, n_items, n_factors=16, lr=0.01, reg=0.02, n_epochs=20, seed=42):
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.rng = np.random.default_rng(seed)
        self.user_factors = 0.1 * self.rng.standard_normal((n_users, n_factors))
        self.item_factors = 0.1 * self.rng.standard_normal((n_items, n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        self.global_mean = 0.0

    def fit(self, df):
        """Train the MF model with SGD."""
        self.global_mean = df['rating'].mean()
        data = df[['user_id', 'item_id', 'rating']].to_numpy(dtype=float)

        for epoch in range(self.n_epochs):
            self.rng.shuffle(data)
            se = 0.0
            for u_id, i_id, r in data:
                u = int(u_id) - 1
                i = int(i_id) - 1
                if u < 0 or u >= self.n_users or i < 0 or i >= self.n_items:
                    continue  # skip invalid IDs
                pred = self.predict_single(u, i)
                err = r - pred
                se += err * err
                pu = self.user_factors[u].copy()
                qi = self.item_factors[i].copy()
                self.user_factors[u] += self.lr * (err * qi - self.reg * pu)
                self.item_factors[i] += self.lr * (err * pu - self.reg * qi)
                self.user_bias[u] += self.lr * (err - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (err - self.reg * self.item_bias[i])
            rmse = (se / len(data)) ** 0.5
            print(f"Epoch {epoch+1}/{self.n_epochs} - RMSE: {rmse:.4f}")

    def predict_single(self, u, i):
        """Predict the rating for a single user-item pair."""
        return (
            self.global_mean
            + self.user_bias[u]
            + self.item_bias[i]
            + self.user_factors[u] @ self.item_factors[i]
        )

    def predict_top_n_for_user(self, user_id, known_items, n=10):
        """Recommend top-N items for a given user, excluding known items."""
        u = user_id - 1
        scores = (
            self.global_mean
            + self.user_bias[u]
            + self.item_bias[:self.n_items]
            + self.item_factors[:self.n_items] @ self.user_factors[u]
        )
        # Create mask for valid items
        mask = np.ones(self.n_items, dtype=bool)
        for iid in known_items:
            if 1 <= iid <= self.n_items:
                mask[iid - 1] = False
            else:
                print(f"Warning: Ignoring invalid item_id={iid}")
        available_ids = np.arange(1, self.n_items + 1)[mask]
        ranked = np.argsort(scores[mask])[::-1]
        top_items = available_ids[ranked][:n]
        top_scores = scores[available_ids[ranked] - 1][:n]
        return list(zip(top_items.tolist(), top_scores.tolist()))

def train_and_save(ratings_path, model_dir, n_factors=16, lr=0.02, reg=0.02, n_epochs=25):
    ratings = pd.read_csv(ratings_path)
    n_users = int(ratings['user_id'].max())
    n_items = int(ratings['item_id'].max())
    mf = MFRecommender(n_users, n_items, n_factors=n_factors, lr=lr, reg=reg, n_epochs=n_epochs)
    mf.fit(ratings)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(model_dir / "mf_model.npz",
             user_factors=mf.user_factors,
             item_factors=mf.item_factors,
             user_bias=mf.user_bias,
             item_bias=mf.item_bias,
             global_mean=mf.global_mean)
    meta = {"n_users": n_users, "n_items": n_items, "n_factors": n_factors}
    (model_dir / "meta.json").write_text(str(meta))
    print("Model saved to", model_dir / "mf_model.npz")

def load_model(model_dir):
    model_dir = Path(model_dir)
    data = np.load(model_dir / "mf_model.npz", allow_pickle=True)
    meta = eval((model_dir / "meta.json").read_text())
    mf = MFRecommender(meta["n_users"], meta["n_items"], n_factors=meta["n_factors"])
    mf.user_factors = data["user_factors"]
    mf.item_factors = data["item_factors"]
    mf.user_bias = data["user_bias"]
    mf.item_bias = data["item_bias"]
    mf.global_mean = float(data["global_mean"])
    return mf
