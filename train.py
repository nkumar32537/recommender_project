from model import train_and_save

if __name__ == "__main__":
    # Trains on data/ratings.csv and writes models/mf_model.npz
    train_and_save("data/ratings.csv", "models", n_factors=16, lr=0.02, reg=0.02, n_epochs=30)
