from flask import Flask, render_template, request
import pandas as pd
from pathlib import Path
from model import load_model

app = Flask(__name__)

BASE = Path(__file__).parent
movies = pd.read_csv(BASE / "data" / "movies.csv")
ratings = pd.read_csv(BASE / "data" / "ratings.csv")
users = pd.read_csv(BASE / "data" / "users.csv")

MODEL_DIR = BASE / "models"
recommender = None
if (MODEL_DIR / "mf_model.npz").exists():
    recommender = load_model(MODEL_DIR)
else:
    recommender = None

@app.route("/", methods=["GET"])
def index():
    # show a simple form: choose a user, get recommendations
    return render_template("index.html",
                           users=users.to_dict(orient="records"),
                           model_ready=recommender is not None)

@app.route("/recommend", methods=["POST"])
def recommend():
    user_id = int(request.form.get("user_id"))
    # items the user has rated
    known = set(ratings.loc[ratings["user_id"]==user_id, "item_id"].tolist())
    if recommender is None:
        recs = []
        msg = "Model not trained yet. Please train and refresh."
    else:
        rec_pairs = recommender.predict_top_n_for_user(user_id, known_items=known, n=10)
        df = pd.DataFrame(rec_pairs, columns=["item_id","score"]).merge(movies, on="item_id", how="left")
        recs = df.to_dict(orient="records")
        msg = None
    return render_template("results.html", user_id=user_id, recs=recs, msg=msg)

if __name__ == "__main__":
    app.run(debug=True)
