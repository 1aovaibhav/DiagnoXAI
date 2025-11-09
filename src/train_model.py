import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pickle
import sys

# --- NEW: Import additional classifiers for comparison ---
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

def train_model():
    # --- 1. Load Data ---
    try:
        df = pd.read_csv('../data/dataset.csv')
    except FileNotFoundError:
        print("Error: 'dataset.csv' not found.")
        print("Please make sure the file is in the same directory as this script and try again.")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred while loading the CSV: {e}")
        sys.exit(1)

    print("--- Data successfully loaded ---")

    # --- 2. Data Preprocessing ---
    df.columns = df.columns.str.strip()
    target_column = 'Disease'
    if target_column not in df.columns:
        print(f"\nError: Target column '{target_column}' not found in dataset.")
        sys.exit(1)
    
    print(f"Target column found: '{target_column}'")
    y = df[target_column].str.strip()
    X_long_format = df.drop(target_column, axis=1)

    print("Pivoting data from long format to wide format...")
    X_stacked = X_long_format.stack()
    X_stacked_clean = X_stacked.str.strip()
    X_dummies = pd.get_dummies(X_stacked_clean, prefix='', prefix_sep='')
    X = X_dummies.groupby(level=0).max()
    print(f"Data transformed into {X.shape[0]} samples and {X.shape[1]} unique symptom features.")
    
    # --- 3. Save Feature/Symptom List ---
    symptom_columns = X.columns.tolist()
    with open('../models/symptom_columns.pkl', 'wb') as f:
        pickle.dump(symptom_columns, f)
    print(f"Saved {len(symptom_columns)} unique symptom columns to 'symptom_columns.pkl'")

    # --- 4. Encode Target Variable ---
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    with open('../models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    print("Saved label encoder to 'label_encoder.pkl'")
    print(f"Found {len(le.classes_)} unique diseases (classes).")
    
    # --- 5. Split Data ---
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    print(f"\nTotal samples: {len(X)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # --- 6. NEW: Define Models for Comparison ---
    
    # This is the model we will save and use for our app
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=30, random_state=42)

    # Dictionary of all models to test
    models_to_test = {
        "Random Forest": rf_model,
        "Decision Tree": DecisionTreeClassifier(max_depth=30, random_state=42),
        "K-Nearest Neighbors (K=7)": KNeighborsClassifier(n_neighbors=7),
        "Support Vector Machine (Linear)": SVC(kernel='linear', random_state=42),
        "Gaussian Naive Bayes": GaussianNB()
    }
    
    print("\n--- Training and Evaluating Models ---")
    
    # Loop through each model, train it, and print its accuracy
    for name, model in models_to_test.items():
        print(f"Training {name}...")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"  > Accuracy for {name}: {accuracy * 100:.2f}%\n")
        except Exception as e:
            print(f"  > FAILED to train {name}. Error: {e}\n")

    print("--------------------------------------")
    
    # --- 7. Save the CHOSEN Model ---
    # We are *only* saving the Random Forest model, so app.py is not affected.
    print("Saving the final 'Random Forest' model to 'random_forest_model.pkl'...")
    with open('../models/random_forest_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    print("Saved trained model to 'random_forest_model.pkl'")

    print("\n--- training.py execution finished successfully! ---")

if __name__ == "__main__":
    train_model()