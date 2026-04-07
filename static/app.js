class InsuranceApp {
    constructor() {
        this.baseURL = window.location.origin;
        this.currentUser = null;
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.checkAuthStatus();
    }

    setupEventListeners() {
        const loginForm = document.getElementById('loginForm');
        const signupForm = document.getElementById('signupForm');
        const predictForm = document.getElementById('predictForm');

        if (loginForm) {
            loginForm.addEventListener('submit', (e) => this.handleLogin(e));
        }
        
        if (signupForm) {
            signupForm.addEventListener('submit', (e) => this.handleSignup(e));
        }
        
        if (predictForm) {
            predictForm.addEventListener('submit', (e) => this.handlePredict(e));
        }
    }

    async apiCall(endpoint, method = 'GET', data = null) {
        try {
            const options = {
                method,
                headers: {
                    'Content-Type': 'application/json',
                }
            };

            if (data) {
                options.body = JSON.stringify(data);
            }

            const response = await fetch(`${this.baseURL}/api${endpoint}`, options);
            const result = await response.json();
            
            if (!response.ok) {
                throw new Error(result.message || 'API request failed');
            }
            
            return result;
        } catch (error) {
            console.error('API Error:', error);
            this.showNotification(error.message, 'error');
            throw error;
        }
    }

    async handleLogin(e) {
        e.preventDefault();
        
        const formData = new FormData(e.target);
        const data = {
            username: formData.get('username'),
            password: formData.get('password')
        };

        try {
            const result = await this.apiCall('/auth/login', 'POST', data);
            
            if (result.success) {
                this.currentUser = result.user;
                localStorage.setItem('currentUser', JSON.stringify(this.currentUser));
                this.showNotification('Login successful!', 'success');
                setTimeout(() => {
                    window.location.href = '/modern/home';
                }, 1000);
            }
        } catch (error) {
            // Error handled in apiCall
        }
    }

    async handleSignup(e) {
        e.preventDefault();
        
        const formData = new FormData(e.target);
        const data = {
            fullName: formData.get('fullName'),
            email: formData.get('email'),
            username: formData.get('username'),
            password: formData.get('password')
        };

        try {
            const result = await this.apiCall('/auth/signup', 'POST', data);
            
            if (result.success) {
                this.showNotification('Account created successfully! Please login.', 'success');
                setTimeout(() => {
                    window.location.href = '/modern/login';
                }, 1500);
            }
        } catch (error) {
            // Error handled in apiCall
        }
    }

    async handlePredict(e) {
        e.preventDefault();
        
        const formData = new FormData(e.target);
        const data = {
            policy_tenure: parseFloat(formData.get('policy_tenure')),
            age_of_car: parseFloat(formData.get('age_of_car')),
            age_of_policyholder: parseFloat(formData.get('age_of_policyholder')),
            population_density: parseFloat(formData.get('population_density')),
            airbags: parseInt(formData.get('airbags')),
            displacement: parseFloat(formData.get('displacement')),
            cylinder: parseInt(formData.get('cylinder')),
            ncap_rating: parseInt(formData.get('ncap_rating'))
        };

        try {
            const result = await this.apiCall('/predict', 'POST', data);
            
            if (result.success) {
                this.showPredictionResult(result.prediction);
                this.showNotification('Prediction completed successfully!', 'success');
            }
        } catch (error) {
            // Error handled in apiCall
        }
    }

    showPredictionResult(prediction) {
        const resultDiv = document.getElementById('predictionResult');
        if (resultDiv) {
            resultDiv.innerHTML = `
                <div class="prediction-result">
                    <h3>Prediction Result</h3>
                    <p class="prediction-value">Severity: <strong>${prediction}</strong></p>
                    <p class="prediction-interpretation">
                        ${this.interpretPrediction(prediction)}
                    </p>
                </div>
            `;
            resultDiv.style.display = 'block';
        }
    }

    interpretPrediction(prediction) {
        if (prediction === 0) {
            return 'Low severity claim expected';
        } else if (prediction === 1) {
            return 'Medium severity claim expected';
        } else {
            return 'High severity claim expected';
        }
    }

    checkAuthStatus() {
        const storedUser = localStorage.getItem('currentUser');
        if (storedUser) {
            this.currentUser = JSON.parse(storedUser);
        }
    }

    logout() {
        this.currentUser = null;
        localStorage.removeItem('currentUser');
        window.location.href = '/modern/login';
    }

    showNotification(message, type = 'info') {
        const notification = document.createElement('div');
        notification.className = `notification ${type}`;
        notification.textContent = message;
        
        document.body.appendChild(notification);
        
        setTimeout(() => {
            notification.remove();
        }, 3000);
    }
}

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.insuranceApp = new InsuranceApp();
});

// Global logout function
function logout() {
    if (window.insuranceApp) {
        window.insuranceApp.logout();
    }
}
