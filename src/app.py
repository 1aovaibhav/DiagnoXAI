import pickle
import numpy as np
import sys
import shap

def run_test_with_xai():
    # --- 1. Load Models and Data ---
    try:
        # NOTE: I've updated your paths to use '../models/' as in your example
        with open('../models/random_forest_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('../models/label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
        
        with open('../models/symptom_columns.pkl', 'rb') as f:
            symptom_columns = pickle.load(f)
            
        print("--- All .pkl files loaded successfully ---")
        
    except FileNotFoundError as e:
        print(f"Error: Could not find a required file. Make sure all .pkl files are present.")
        print(f"Missing file details: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred while loading files: {e}")
        sys.exit(1)

    # --- 2. Initialize SHAP Explainer ---
    print("Initializing SHAP explainer...")
    explainer = shap.TreeExplainer(model)
    print("SHAP explainer initialized.")

    # --- 3. Hardcoded Symptoms ---
    # User's input list
    test_symptoms = ['itching', 'chills', 'nodal_skin_eruptions', 'dischromic _patches']

    print(f"\nTesting model with hardcoded symptoms:")
    print(f"  {test_symptoms}")

    # --- 4. Preprocess Input ---
    input_vector = np.zeros(len(symptom_columns))
    
    # This (user_symptoms_set) is what the model actually "sees"
    user_symptoms_set_for_logic = set() 
    
    for symptom in test_symptoms:
        symptom_clean = symptom.strip() 
        if symptom_clean in symptom_columns:
            index = symptom_columns.index(symptom_clean)
            input_vector[index] = 1
            print(f"  ✓ Found symptom: '{symptom_clean}' (at index {index})")
            user_symptoms_set_for_logic.add(symptom_clean) # Add the cleaned/found symptom
        else:
            print(f"  ! Warning: Symptom '{symptom_clean}' not in model's vocabulary. Skipping.")
            
    input_vector = input_vector.reshape(1, -1) # Reshape for model

    # --- 5. Make Prediction (Same as before) ---
    prediction_numeric = model.predict(input_vector)
    predicted_class_index = prediction_numeric[0]
    prediction_name = le.inverse_transform([predicted_class_index])
    disease = prediction_name[0]

    print("\n--- Model Prediction ---")
    print(f"Predicted Disease: {disease}")
    print("------------------------")

    # --- 6. XAI Explanation (WITH NEW SPLIT LOGIC) ---
    print("\n--- XAI Explanation (SHAP Values) ---")
    print(f"Showing contributions for the prediction: '{disease}'\n")

    # 1. Calculate SHAP values
    shap_values = explainer.shap_values(input_vector)

    # 2. Get the SHAP values for *our predicted class*
    shap_values_for_prediction = shap_values[0][:, predicted_class_index]
    
    # 3. Map values to symptom names and filter
    contributions = []
    for symptom, shap_val in zip(symptom_columns, shap_values_for_prediction):
        if shap_val != 0:
            contributions.append({
                "symptom_clean": symptom.replace('_', ' ').title(), # For display
                "symptom_raw": symptom,                             # For logic
                "value": shap_val
            })
    
    # 4. Sort by the *absolute* impact (most important first)
    contributions.sort(key=lambda x: abs(x['value']), reverse=True)

    # 5. Print the results (NEW SPLIT PRINTING)
    print("Base value (average prediction score across all training data):")
    # explainer.expected_value is an array (one value per class)
    print(f"  {explainer.expected_value[predicted_class_index]:.4f}\n")
    
    # --- NEW: Splitting logic ---
    top_contributions = contributions[:10] # Get just the top 10
    
    present_contributions = []
    absent_contributions = []
    
    for item in top_contributions:
        # Check if the raw symptom was in the set we built in Step 4
        if item["symptom_raw"] in user_symptoms_set_for_logic:
            present_contributions.append(item)
        else:
            absent_contributions.append(item)

    # --- NEW: Printing the split lists ---
    
    if present_contributions:
        print("Contributions from PRESENT symptoms (user input):")
        for i, item in enumerate(present_contributions, 1):
            print(f"  {i}. {item['symptom_clean']}: {item['value']:.4f}")
    
    if absent_contributions:
        print("\nContributions from ABSENT symptoms (not in user input):")
        for i, item in enumerate(absent_contributions, 1):
            print(f"  {i}. {item['symptom_clean']}: {item['value']:.4f}")
            
    print("---------------------------------")
    
    # --- 7. Confidence (Same as before) ---
    probabilities = model.predict_proba(input_vector)[0]
    confidence = probabilities[predicted_class_index]
    
    print(f"\nConfidence: {confidence * 100:.2f}%")
    print("------------------------")


if __name__ == "__main__":
    run_test_with_xai()