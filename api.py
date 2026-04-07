from flask import Blueprint, request, jsonify
from models import db, User
from validation import (validate_email, validate_username, validate_password, 
                       validate_full_name, validate_prediction_features, 
                       handle_validation_error)
import joblib
import pandas as pd
import os

api_bp = Blueprint('api', __name__, url_prefix='/api')

model = joblib.load('model.pkl')

@api_bp.route('/auth/login', methods=['POST'])
@handle_validation_error
def api_login():
    data = request.get_json()
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()
    
    if not username or not password:
        return jsonify({
            'success': False,
            'message': 'Username and password are required'
        }), 400
    
    user = User.query.filter_by(username=username, password=password).first()
    
    if user:
        return jsonify({
            'success': True,
            'message': 'Login successful',
            'user': {
                'id': user.id,
                'username': user.username,
                'full_name': user.full_name,
                'email': user.email
            }
        }), 200
    else:
        return jsonify({
            'success': False,
            'message': 'Invalid username or password'
        }), 401

@api_bp.route('/auth/signup', methods=['POST'])
@handle_validation_error
def api_signup():
    data = request.get_json()
    fullname = data.get('fullName', '').strip()
    email = data.get('email', '').strip()
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()
    
    # Validate input
    validate_full_name(fullname)
    validate_email(email)
    validate_username(username)
    validate_password(password)
    
    existing_user = User.query.filter_by(username=username).first()
    if existing_user:
        return jsonify({
            'success': False,
            'message': 'Username already exists'
        }), 400
    
    existing_email = User.query.filter_by(email=email).first()
    if existing_email:
        return jsonify({
            'success': False,
            'message': 'Email already exists'
        }), 400
    
    new_user = User(full_name=fullname, email=email, username=username, password=password)
    db.session.add(new_user)
    db.session.commit()
    
    return jsonify({
        'success': True,
        'message': 'Account created successfully',
        'user': {
            'id': new_user.id,
            'username': new_user.username,
            'full_name': new_user.full_name,
            'email': new_user.email
        }
    }), 201

@api_bp.route('/predict', methods=['POST'])
@handle_validation_error
def api_predict():
    data = request.get_json()
    
    # Validate input features
    validate_prediction_features(data)
    
    input_features = [
        float(data['policy_tenure']),
        float(data['age_of_car']),
        float(data['age_of_policyholder']),
        float(data['population_density']),
        int(data['airbags']),
        float(data['displacement']),
        int(data['cylinder']),
        int(data['ncap_rating']),
    ]
    
    prediction = int(model.predict([input_features])[0])
    
    record = input_features + [prediction]
    columns = ['policy_tenure', 'age_of_car', 'age_of_policyholder', 'population_density',
               'airbags', 'displacement', 'cylinder', 'ncap_rating', 'prediction']
    
    file_path = 'predictions.csv'
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df.loc[len(df)] = record
    else:
        df = pd.DataFrame([record], columns=columns)
    
    df.to_csv(file_path, index=False)
    
    return jsonify({
        'success': True,
        'prediction': prediction,
        'message': f'Predicted severity: {prediction}'
    }), 200

@api_bp.route('/predictions', methods=['GET'])
@handle_validation_error
def api_get_predictions():
    file_path = 'predictions.csv'
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        return jsonify({
            'success': True,
            'data': df.to_dict('records'),
            'count': len(df)
        }), 200
    else:
        return jsonify({
            'success': True,
            'data': [],
            'count': 0
        }), 200
