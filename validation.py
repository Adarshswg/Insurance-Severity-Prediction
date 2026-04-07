import re
from flask import jsonify

class ValidationError(Exception):
    pass

def validate_email(email):
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    if not re.match(pattern, email):
        raise ValidationError("Invalid email format")
    return True

def validate_username(username):
    if len(username) < 3:
        raise ValidationError("Username must be at least 3 characters long")
    if len(username) > 20:
        raise ValidationError("Username must be less than 20 characters")
    if not re.match(r'^[a-zA-Z0-9_]+$', username):
        raise ValidationError("Username can only contain letters, numbers, and underscores")
    return True

def validate_password(password):
    if len(password) < 6:
        raise ValidationError("Password must be at least 6 characters long")
    if len(password) > 50:
        raise ValidationError("Password must be less than 50 characters")
    return True

def validate_full_name(full_name):
    if len(full_name) < 2:
        raise ValidationError("Full name must be at least 2 characters long")
    if len(full_name) > 100:
        raise ValidationError("Full name must be less than 100 characters")
    return True

def validate_prediction_features(data):
    required_fields = [
        'policy_tenure', 'age_of_car', 'age_of_policyholder',
        'population_density', 'airbags', 'displacement',
        'cylinder', 'ncap_rating'
    ]
    
    for field in required_fields:
        if field not in data:
            raise ValidationError(f"Missing required field: {field}")
    
    # Validate ranges
    if float(data['policy_tenure']) < 0 or float(data['policy_tenure']) > 50:
        raise ValidationError("Policy tenure must be between 0 and 50 years")
    
    if float(data['age_of_car']) < 0 or float(data['age_of_car']) > 50:
        raise ValidationError("Age of car must be between 0 and 50 years")
    
    if float(data['age_of_policyholder']) < 18 or float(data['age_of_policyholder']) > 100:
        raise ValidationError("Policyholder age must be between 18 and 100 years")
    
    if float(data['population_density']) < 0:
        raise ValidationError("Population density must be positive")
    
    if int(data['airbags']) < 0 or int(data['airbags']) > 20:
        raise ValidationError("Number of airbags must be between 0 and 20")
    
    if float(data['displacement']) < 0 or float(data['displacement']) > 10000:
        raise ValidationError("Engine displacement must be between 0 and 10000 cc")
    
    if int(data['cylinder']) < 1 or int(data['cylinder']) > 16:
        raise ValidationError("Number of cylinders must be between 1 and 16")
    
    if int(data['ncap_rating']) < 1 or int(data['ncap_rating']) > 5:
        raise ValidationError("NCAP rating must be between 1 and 5")
    
    return True

def handle_validation_error(func):
    import functools
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ValidationError as e:
            return jsonify({
                'success': False,
                'message': str(e)
            }), 400
        except Exception as e:
            return jsonify({
                'success': False,
                'message': f'Internal server error: {str(e)}'
            }), 500
    
    # Set a unique name for each wrapped function
    wrapper.__name__ = f"{func.__name__}_wrapper"
    return wrapper
