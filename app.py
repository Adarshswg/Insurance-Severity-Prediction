import pandas as pd
import os
from flask import Flask, render_template, request, redirect, url_for, session, flash
import joblib
import numpy as np
from models import db, User
from api import api_bp


app = Flask(__name__)
app.secret_key = 'your_secret_key' 

app.register_blueprint(api_bp)

model = joblib.load('model.pkl')

@app.route('/')
def root():
    return redirect(url_for('modern_login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user = User.query.filter_by(username=username, password=password).first()
      
        if user:
            session['user'] = user.username
            flash('Logged in successfully!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password', 'danger')

    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        fullname = request.form['fullName']
        email = request.form['email']
        username = request.form['username']
        password = request.form['password']

        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash('Username already exists', 'warning')
            return render_template('signup.html')


        new_user = User(full_name=fullname, email=email, username=username, password=password)
        db.session.add(new_user)
        db.session.commit()

        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('signup.html')

@app.route('/home')
def home():
    if 'user' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'user' not in session:
            flash("Please log in first.", "warning")
            return redirect(url_for('login'))

        input_features = [
            float(request.form['policy_tenure']),
            float(request.form['age_of_car']),
            float(request.form['age_of_policyholder']),
            float(request.form['population_density']),
            int(request.form['airbags']),
            float(request.form['displacement']),
            int(request.form['cylinder']),
            int(request.form['ncap_rating']),
        ]

        prediction = int(model.predict([input_features])[0])

        # Save input + prediction to CSV
        record = input_features + [prediction]
        columns = ['policy_tenure', 'age_of_car', 'age_of_policyholder', 'population_density',
                   'airbags', 'displacement', 'cylinder', 'ncap_rating', 'prediction']

        # Check if file exists
        file_path = 'predictions.csv'
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df.loc[len(df)] = record  # append new row
        else:
            df = pd.DataFrame([record], columns=columns)

        df.to_csv(file_path, index=False)

        return render_template('predict.html', prediction=prediction)

    except Exception as e:
        return f"Error: {e}"


    
@app.route('/index')
def index():
     return render_template('index.html')

# Modern UI Routes
@app.route('/modern/login')
def modern_login():
    return render_template('modern_login.html')

@app.route('/modern/signup')
def modern_signup():
    return render_template('modern_signup.html')

@app.route('/modern/home')
def modern_home():
    return render_template('modern_home.html', show_nav=True, user={'username': 'User'})

@app.route('/modern')
def modern_root():
    return redirect(url_for('modern_login'))

# Config for SQLite database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# # Initialize the database
db.init_app(app)

# Create DB once before first request
@app.before_request
def create_tables():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True)
