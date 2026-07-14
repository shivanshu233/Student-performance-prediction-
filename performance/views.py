from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
import joblib
import numpy as np
import os

# Load models and scaler
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_PATH = os.path.join(BASE_DIR, 'ml_models')

models = {
    'Logistic Regression': joblib.load(os.path.join(MODELS_PATH, 'logistic_regression.pkl')),
    'Random Forest': joblib.load(os.path.join(MODELS_PATH, 'random_forest.pkl')),
    'SVM': joblib.load(os.path.join(MODELS_PATH, 'svm.pkl')),
    'KNN': joblib.load(os.path.join(MODELS_PATH, 'knn.pkl')),
}
scaler = joblib.load(os.path.join(MODELS_PATH, 'scaler.pkl'))

def register(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('login')
    else:
        form = UserCreationForm()
    return render(request, 'register.html', {'form': form})

@login_required
def home(request):
    return render(request, 'home.html')

@login_required
def predict(request):
    if request.method == 'POST':
        # Get all 12 inputs
        inputs = [
            float(request.POST['study_hours']),
            float(request.POST['sleep_hours']),
            float(request.POST['social_media']),
            float(request.POST['screen_time']),
            float(request.POST['diet_quality']),
            float(request.POST['mental_health']),
            float(request.POST['physical_activity']),
            float(request.POST['attendance']),
            float(request.POST['stress_level']),
            float(request.POST['internet_usage']),
            float(request.POST['extra_curricular']),
            float(request.POST['time_management']),
        ]
        
        # Preprocess
        input_array = np.array(inputs).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        
        # Predict using all models
        results = {}
        for name, model in models.items():
            pred = model.predict(input_scaled)[0]
            label = ['Low', 'Medium', 'High'][pred]
            results[name] = label
            
        # For simplicity, we use the Best Model (Logistic Regression from our training) as main result
        main_result = results['Logistic Regression']
        
        return render(request, 'result.html', {
            'main_result': main_result,
            'all_results': results
        })
    return redirect('home')

@login_required
def comparison(request):
    # Static accuracies from our training run
    accuracies = {
        'Logistic Regression': 97.50,
        'SVM': 89.00,
        'Random Forest': 81.50,
        'KNN': 65.00
    }
    best = "Logistic Regression"
    return render(request, 'comparison.html', {'accuracies': accuracies, 'best': best})
