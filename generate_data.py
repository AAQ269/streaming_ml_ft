from sklearn.datasets import make_classification

def generate_data(n_samples=5000):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    return X, y

if __name__ == "__main__":
    X, y = generate_data()
    print(X.shape, y.shape)