import boto3
import json

def predict_with_sagemaker(patient_data):
    """
    Call SageMaker endpoint for prediction
    """
    try:
        # Initialize SageMaker runtime client
        runtime = boto3.client('sagemaker-runtime')
        
        # Prepare payload
        payload = {
            'age': patient_data['age'],
            'blood_pressure': patient_data['blood_pressure'],
            'cholesterol': patient_data['cholesterol'],
            'blood_sugar': patient_data['blood_sugar'],
            'bmi': patient_data['bmi'],
            'previous_admissions': patient_data['previous_admissions'],
            'medication_count': patient_data['medication_count'],
            'chronic_conditions': patient_data['chronic_conditions'],
            'length_of_stay': patient_data['length_of_stay'],
            'emergency_visits': patient_data['emergency_visits']
        }
        
        # Call SageMaker endpoint
        response = runtime.invoke_endpoint(
            EndpointName='patient-risk-prediction-endpoint',
            ContentType='application/json',
            Body=json.dumps(payload)
        )
        
        # Parse response
        result = json.loads(response['Body'].read().decode())
        return result['risk_score']
        
    except Exception as e:
        st.error(f"SageMaker endpoint error: {e}")
        # Fallback to local calculation
        return calculate_risk(**patient_data)

# In your dashboard button click, replace:
# risk_score = calculate_risk(...)
# with:
# risk_score = predict_with_sagemaker(patient_data)