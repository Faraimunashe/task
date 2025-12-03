
import pandas as pd
import joblib

def load_model_artifacts():
    """Load all model artifacts."""
    model = joblib.load('saved_models/student_performance_model.pkl')
    encoders = joblib.load('saved_models/label_encoders.pkl')
    feature_cols = joblib.load('saved_models/feature_columns.pkl')
    metadata = joblib.load('saved_models/model_metadata.pkl')
    return model, encoders, feature_cols, metadata

def predict_student_performance(student_data, model, encoders, feature_cols):
    """
    Predict whether a student will pass or fail.

    Parameters:
    -----------
    student_data : dict or pandas.Series
        Dictionary or Series containing student features
    model : trained model
        The loaded machine learning model
    encoders : dict
        Dictionary of label encoders for categorical features
    feature_cols : list
        List of feature column names in correct order

    Returns:
    --------
    dict : Dictionary containing prediction and probabilities
    """

    if isinstance(student_data, dict):
        student_df = pd.DataFrame([student_data])
    else:
        student_df = pd.DataFrame([student_data])


    missing_features = set(feature_cols) - set(student_df.columns)
    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")


    student_features = student_df[feature_cols].copy()

    for col, encoder in encoders.items():
        if col in student_features.columns:
            try:
                student_features[col] = encoder.transform(student_features[col])
            except ValueError:
                
                student_features[col] = encoder.transform([encoder.classes_[0]])[0]


    prediction = model.predict(student_features)[0]
    probabilities = model.predict_proba(student_features)[0]

    return {
        'prediction': 'Pass' if prediction == 1 else 'Fail',
        'probability_pass': probabilities[1],
        'probability_fail': probabilities[0],
        'confidence': max(probabilities)
    }


if __name__ == "__main__":
    # Load model
    model, encoders, feature_cols, metadata = load_model_artifacts()

    # Example student data
    new_student = {
        'school': 'GP',
        'sex': 'F',
        'age': 16,
        'address': 'U',
        'famsize': 'GT3',
        'Pstatus': 'T',
        'Medu': 4,
        'Fedu': 4,
        'Mjob': 'teacher',
        'Fjob': 'health',
        'reason': 'reputation',
        'guardian': 'mother',
        'traveltime': 1,
        'studytime': 3,
        'failures': 0,
        'schoolsup': 'no',
        'famsup': 'yes',
        'paid': 'no',
        'activities': 'yes',
        'nursery': 'yes',
        'higher': 'yes',
        'internet': 'yes',
        'romantic': 'no',
        'famrel': 5,
        'freetime': 3,
        'goout': 2,
        'Dalc': 1,
        'Walc': 1,
        'health': 5,
        'absences': 0
    }

    # Make prediction
    result = predict_student_performance(new_student, model, encoders, feature_cols)
    print(f"Prediction: {result['prediction']}")
    print(f"Probability of Pass: {result['probability_pass']:.2%}")
