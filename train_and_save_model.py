from sklearn.datasets import load_iris
from sklearn.linear model import LogisticRegression
import pickle

# ===============================
# Load Iris Dataset
# ===============================
iris = load_iris()

X = iris.data               # Features
y = iris.target             # Labels

# Feature names and target names
feature_names = iris.feature_names
target_names = iris.target_names

# ===============================
# Train Logistic Regression Model
# ===============================
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# ===============================
# Save Model and Metadata
# ===============================
with open('iris_logistic_regression.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)

with open('target_names.pkl', 'wb') as f:
    pickle.dump(target_names, f)

print("✅ Model and files saved successfully!")
