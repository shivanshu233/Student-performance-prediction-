import pandas as pd
import numpy as np

def generate_data(n=1000):
    np.random.seed(42)
    
    data = {
        'Study_Hours': np.random.randint(1, 10, n),
        'Sleep_Hours': np.random.randint(4, 10, n),
        'Social_Media_Usage': np.random.randint(1, 6, n),
        'Screen_Time': np.random.randint(2, 8, n),
        'Diet_Quality': np.random.randint(1, 10, n),
        'Mental_Health_Rating': np.random.randint(1, 10, n),
        'Physical_Activity': np.random.randint(0, 5, n),
        'Attendance': np.random.randint(60, 100, n),
        'Stress_Level': np.random.randint(1, 10, n),
        'Internet_Usage': np.random.randint(1, 8, n),
        'Extra_Curricular': np.random.randint(0, 2, n),
        'Time_Management': np.random.randint(1, 10, n)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate a synthetic score to determine performance
    # Higher study, attendance, and time management lead to better performance
    # Higher stress and social media usage lower the score
    score = (df['Study_Hours'] * 3 + 
             df['Attendance'] * 0.5 + 
             df['Time_Management'] * 2 + 
             df['Sleep_Hours'] * 1 +
             df['Physical_Activity'] * 1) - \
            (df['Social_Media_Usage'] * 2 + df['Stress_Level'] * 1.5)
    
    # Assign Labels: 0=Low, 1=Medium, 2=High
    df['Performance'] = pd.qcut(score, q=3, labels=[0, 1, 2]).astype(int)
    
    df.to_csv('student_performance.csv', index=False)
    print("Dataset generated successfully as 'student_performance.csv'")

if __name__ == "__main__":
    generate_data()
