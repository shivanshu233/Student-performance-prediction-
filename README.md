# Student Performance Prediction using ML & Django

## 1. Introduction
This project aims to predict academic performance levels (Low, Medium, High) based on student lifestyle habits such as study time, sleep patterns, and mental health using Machine Learning classification algorithms integrated into a Django web application.

## 2. Dataset Attributes
The model uses 12 key features:
1. Study Hours
2. Sleep Hours
3. Social Media Usage
4. Screen Time
5. Diet Quality
6. Mental Health Rating
7. Physical Activity
8. Attendance Percentage
9. Stress Level
10. Internet Usage
11. Extra-Curricular Activities (Binary)
12. Time Management Score

## 3. Methodology & Algorithms
We implemented and compared four classification algorithms:
- **Logistic Regression**: Used as the baseline model (Highest Accuracy in our tests).
- **Random Forest Classifier**: Robust ensemble method.
- **Support Vector Machine (SVM)**: Effective in high-dimensional spaces.
- **K-Nearest Neighbors (KNN)**: Instance-based learning.

**Preprocessing Steps:**
- Data normalization using `StandardScaler`.
- Train-Test split (80/20 ratio).
- Model serialization using `joblib`.

## 4. Web Application Features
- **Authentication**: Secure User Registration and Login.
- **Input Form**: User-friendly Bootstrap form for habit data.
- **Prediction Engine**: Real-time inference using pre-trained models.
- **Comparison Dashboard**: Visual comparison of algorithm accuracies.

## 5. How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Setup database:
   ```bash
   python manage.py migrate
   ```
3. Run the application:
   ```bash
   python manage.py runserver
   ```

## 6. Project Flow
User Registration -> Login -> Input Habits -> Model Inference -> Display Results & Comparison.
# Student-performance-prediction-
