import requests
import json

def test_api():
    base_url = "http://localhost:5000/api"
    
    print("Testing API Endpoints...")
    
    # Test signup
    print("\n1. Testing Signup...")
    signup_data = {
        "fullName": "Test User",
        "email": "test@example.com",
        "username": "testuser",
        "password": "testpass123"
    }
    
    try:
        response = requests.post(f"{base_url}/auth/signup", json=signup_data)
        print(f"Signup Status: {response.status_code}")
        print(f"Signup Response: {response.json()}")
    except Exception as e:
        print(f"Signup Error: {e}")
    
    # Test login
    print("\n2. Testing Login...")
    login_data = {
        "username": "testuser",
        "password": "testpass123"
    }
    
    try:
        response = requests.post(f"{base_url}/auth/login", json=login_data)
        print(f"Login Status: {response.status_code}")
        print(f"Login Response: {response.json()}")
    except Exception as e:
        print(f"Login Error: {e}")
    
    # Test prediction
    print("\n3. Testing Prediction...")
    prediction_data = {
        "policy_tenure": 5.0,
        "age_of_car": 3.0,
        "age_of_policyholder": 35,
        "population_density": 1000,
        "airbags": 2,
        "displacement": 1500,
        "cylinder": 4,
        "ncap_rating": 4
    }
    
    try:
        response = requests.post(f"{base_url}/predict", json=prediction_data)
        print(f"Prediction Status: {response.status_code}")
        print(f"Prediction Response: {response.json()}")
    except Exception as e:
        print(f"Prediction Error: {e}")
    
    # Test get predictions
    print("\n4. Testing Get Predictions...")
    try:
        response = requests.get(f"{base_url}/predictions")
        print(f"Get Predictions Status: {response.status_code}")
        print(f"Get Predictions Response: {response.json()}")
    except Exception as e:
        print(f"Get Predictions Error: {e}")

if __name__ == "__main__":
    test_api()
