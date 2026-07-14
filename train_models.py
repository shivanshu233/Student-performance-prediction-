import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def train():
    # Load data
    df = pd.read_csv('student_performance.csv')
    X = df.drop('Performance', axis=1)
    y = df['Performance']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling (Essential for SVM and KNN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, 'ml_models/scaler.pkl')

    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(),
        'Random Forest': RandomForestClassifier(n_estimators=100),
        'SVM': SVC(probability=True),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }

    results = {}

    # Train and save each model
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        
        # Save model
        filename = f"ml_models/{name.lower().replace(' ', '_')}.pkl"
        joblib.dump(model, filename)
        print(f"Trained {name}: Accuracy = {acc:.4f}")

    # Identify the best model
    best_model = max(results, key=results.get)
    print(f"\nBest Performing Model: {best_model} ({results[best_model]:.4f})")

if __name__ == "__main__":
    train()
