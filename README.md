<<<<<<< HEAD
# Insurance Severity Prediction App

A modern web application for predicting insurance claim severity using **Random Forest Classifier** machine learning model.

## Features

- **User Authentication**: Secure login and signup system
- **Prediction API**: RESTful API endpoints for insurance severity prediction
- **Modern UI**: Responsive frontend with modern design
- **Data Validation**: Comprehensive input validation and error handling
- **History Tracking**: View prediction history
- **Real-time Updates**: Dynamic frontend with JavaScript

## Tech Stack

- **Backend**: Flask, Python
- **Machine Learning**: Random Forest Classifier, SMOTE for class imbalance
- **Database**: SQLite with SQLAlchemy ORM
- **Frontend**: HTML5, CSS3, JavaScript
- **Visualization**: Matplotlib, Seaborn, Plotly

## Project Structure

```
insurance_app/
├── app.py                 # Main Flask application
├── api.py                 # API endpoints
├── models.py              # Database models
├── config.py              # Configuration settings
├── validation.py          # Input validation
├── requirements.txt       # Python dependencies
├── model.pkl             # Trained ML model
├── static/               # Static files
│   ├── app.js           # Frontend JavaScript
│   ├── modern.css       # Modern styles
│   └── style.css        # Legacy styles
├── templates/            # HTML templates
│   ├── modern_*.html    # Modern UI templates
│   └── *.html           # Legacy templates
└── instance/            # Instance files (database)
```

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd insurance_app
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

## API Endpoints

### Authentication
- `POST /api/auth/login` - User login
- `POST /api/auth/signup` - User registration

### Prediction
- `POST /api/predict` - Make insurance severity prediction
- `GET /api/predictions` - Get prediction history

## Usage

### Modern UI
- Login: `http://localhost:5000/modern/login`
- Signup: `http://localhost:5000/modern/signup`
- Home: `http://localhost:5000/modern/home`

### Legacy UI
- Login: `http://localhost:5000/login`
- Signup: `http://localhost:5000/signup`
- Home: `http://localhost:5000/home`

## Configuration

Environment variables:
- `SECRET_KEY`: Flask secret key
- `DATABASE_URL`: Database connection string
- `MODEL_PATH`: Path to ML model file
- `PREDICTIONS_CSV`: Path to predictions CSV file

## Model Details

### **Random Forest Classifier**
- **Number of Trees**: 100
- **Max Depth**: 10
- **Handling Class Imbalance**: SMOTE (Synthetic Minority Over-sampling Technique)
- **Training Data**: 58,592 samples (after cleaning)
- **Features Used**: 8 insurance-related features

### **Model Performance**
- **Accuracy**: ~63% (on test set)
- **Precision**: 96% for class 0, 10% for class 1
- **Recall**: 64% for class 0, 56% for class 1
- **F1-Score**: 0.76 (weighted average)

### **Feature Importance**
1. **Age of Car**: 46.7% (most important)
2. **Policy Tenure**: 24.5%
3. **Age of Policyholder**: 15.3%
4. **Population Density**: 5.2%
5. **Engine Displacement**: 3.7%
6. **NCAP Rating**: 2.6%
7. **Number of Cylinders**: 1.2%
8. **Airbags**: 0.7%

## Model Features

The prediction model uses the following features:
- Policy tenure (years)
- Age of car (years)
- Age of policyholder
- Population density
- Number of airbags
- Engine displacement (cc)
- Number of cylinders
- NCAP safety rating

## Development

### Running in development mode
```bash
export FLASK_ENV=development
python app.py
```

### Testing
```bash
python test_model.py
```

## Security Features

- Input validation and sanitization
- SQL injection prevention
- XSS protection
- CSRF protection (recommended for production)
- Password hashing (recommended for production)

## Production Deployment

1. Set environment variables
2. Use a production database (PostgreSQL, MySQL)
3. Implement password hashing
4. Add CSRF protection
5. Use HTTPS
6. Set up proper logging

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License.
=======
# Insurance-Severity-Prediction
>>>>>>> 988ff9e02ee374dfe244a196868de1766218a4f6
