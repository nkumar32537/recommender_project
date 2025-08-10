

### Nishant Kumar
### University of the Cumberlands
### MSAI-631- B01 Artificial Intelligence for Human-Computer Interaction 
### Summer 2025 Second Bi-Term



# Mini Movie Recommender (Flask + Matrix Factorization)

This project demonstrates a small recommendation system using **matrix factorization (SGD)** with a **synthetic dataset**.
It avoids external ML libraries so that it runs easily on most machines.

## Quick Start

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py   # trains and saves models/mf_model.npz
python app.py     # run Flask app at http://127.0.0.1:5000
```

Then open your browser to http://127.0.0.1:5000 and choose a user to see recommendations.

## Project Structure

- `app.py` — Flask web app to serve recommendations
- `model.py` — Simple MF (matrix factorization) model (SGD)
- `train.py` — Training script
- `data/ratings.csv` — Synthetic ratings (user_id, item_id, rating)
- `data/movies.csv` — Synthetic movie metadata
- `data/users.csv` — Synthetic users
- `templates/` — HTML templates
- `static/css/styles.css` — Basic styling

## Notes

- The dataset is **synthetic** for easy grading. Replace with MovieLens if desired.
- The model is for **assignment only** — not optimized for speed/accuracy, but easy to read.

