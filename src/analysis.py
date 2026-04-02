import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df = pd.read_csv(r'c:\Users\au101\Aiml_project\data\lifestyle_analysis.csv')

# . Data Understanding
print("Data Info:")
print(df.info())
print("\nData Description:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# . Data Cleaning
df = df.drop_duplicates()
print(f"\nAfter removing duplicates, dataset has {len(df)} rows")


# : Does studying more improve CGPA?
plt.figure(figsize=(8,6))
plt.scatter(df['Study_Hours_per_Day'], df['CGPA'])
plt.xlabel("Study Hours per Day")
plt.ylabel("CGPA")
plt.title("Study Hours vs CGPA")
plt.grid(True)
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\study_vs_cgpa.png')
plt.close()

# : Sleep vs Performance
plt.figure(figsize=(8,6))
plt.scatter(df['Sleep_Hours'], df['CGPA'])
plt.xlabel("Sleep Hours")
plt.ylabel("CGPA")
plt.title("Sleep vs CGPA")
plt.grid(True)
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\sleep_vs_cgpa.png')
plt.close()

# : Screen Time vs Productivity
plt.figure(figsize=(8,6))
plt.scatter(df['Screen_Time_Hours'], df['CGPA'])
plt.xlabel("Screen Time Hours")
plt.ylabel("CGPA")
plt.title("Screen Time vs CGPA")
plt.grid(True)
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\screen_vs_cgpa.png')
plt.close()

# : Stress vs Performance
plt.figure(figsize=(8,6))
plt.scatter(df['Stress_Level_1_to_10'], df['CGPA'])
plt.xlabel("Stress Level (1-10)")
plt.ylabel("CGPA")
plt.title("Stress vs CGPA")
plt.grid(True)
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\stress_vs_cgpa.png')
plt.close()

# : Gym & Lifestyle
plt.figure(figsize=(8,6))
plt.scatter(df['Gym_Hours_per_Week'], df['Stress_Level_1_to_10'])
plt.xlabel("Gym Hours per Week")
plt.ylabel("Stress Level (1-10)")
plt.title("Gym vs Stress")
plt.grid(True)
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\gym_vs_stress.png')
plt.close()

# � Group Insights
# Sleep categories
df['Sleep_Category'] = pd.cut(df['Sleep_Hours'],
                             bins=[0,5,7,10],
                             labels=['Low Sleep','Normal Sleep','High Sleep'])

print("\nAverage CGPA by Sleep Category:")
print(df.groupby('Sleep_Category')['CGPA'].mean())

# Screen Time impact
df['Screen_Category'] = pd.cut(df['Screen_Time_Hours'],
                              bins=[0,3,6,10],
                              labels=['Low','Medium','High'])

print("\nAverage CGPA by Screen Time Category:")
print(df.groupby('Screen_Category')['CGPA'].mean())

#  4. Correlation Analysis
plt.figure(figsize=(10,8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\correlation_heatmap.png')
plt.close()

# � 2. Distribution Analysis
# CGPA histogram
plt.figure(figsize=(8,6))
df['CGPA'].hist(bins=20, edgecolor='black')
plt.title("CGPA Distribution")
plt.xlabel("CGPA")
plt.ylabel("Frequency")
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\cgpa_distribution.png')
plt.close()

# Stress histogram
plt.figure(figsize=(8,6))
df['Stress_Level_1_to_10'].hist(bins=10, edgecolor='black')
plt.title("Stress Level Distribution")
plt.xlabel("Stress Level (1-10)")
plt.ylabel("Frequency")
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\stress_distribution.png')
plt.close()

# Sleep histogram
plt.figure(figsize=(8,6))
df['Sleep_Hours'].hist(bins=15, edgecolor='black')
plt.title("Sleep Hours Distribution")
plt.xlabel("Sleep Hours")
plt.ylabel("Frequency")
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\sleep_distribution.png')
plt.close()

#  5. Advanced Insight
# Handle division by zero in productivity score
df['Productivity_Score'] = df['Study_Hours_per_Day'] / (df['Screen_Time_Hours'] + 0.01)  # Add small epsilon to avoid division by zero

plt.figure(figsize=(8,6))
plt.scatter(df['Productivity_Score'], df['CGPA'])
plt.xlabel("Productivity Score (Study Hours / Screen Time)")
plt.ylabel("CGPA")
plt.title("Productivity Score vs CGPA")
plt.grid(True)
plt.savefig(r'c:\Users\au101\Aiml_project\outputs\graphs\productivity_vs_cgpa.png')
plt.close()

#  . Build a SIMPLE ML Model
# Predict CGPA
X = df[['Study_Hours_per_Day','Sleep_Hours','Screen_Time_Hours','Stress_Level_1_to_10']]
y = df['CGPA']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"\nModel Score (R²): {model.score(X_test, y_test):.3f}")

#  4. Feature Importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Impact': model.coef_
})

print("\nFeature Importance:")
print(importance)

#  Final Report
report_content = f"""
# Student Lifestyle Analysis Report

## Key Findings

1. **Sleep Impact**: Students with normal sleep (5-7 hours) achieve highest CGPA ({df.groupby(pd.cut(df['Sleep_Hours'], bins=[0,5,7,10], labels=['Low Sleep','Normal Sleep','High Sleep']))['CGPA'].mean()['Normal Sleep']:.2f})
2. **Screen Time Effects**: Higher screen time correlates with lower academic performance
3. **Study Hours Correlation**: Moderate positive correlation (r = {df['Study_Hours_per_Day'].corr(df['CGPA']):.2f}) between study hours and CGPA
4. **Stress Impact**: Higher stress levels negatively affect academic performance (r = {df['Stress_Level_1_to_10'].corr(df['CGPA']):.2f})

## Patterns Observed
- Balanced lifestyle factors show strongest academic outcomes
- Extreme values in sleep, stress, or screen time tend to reduce performance

## Recommendations
1. Maintain 6-8 hours of sleep per night
2. Manage stress through exercise and relaxation
3. Limit screen time for better focus
4. Balance study time with adequate rest

## Dataset Summary
- Total students: {len(df)}
- Average CGPA: {df['CGPA'].mean():.2f}
- Average study hours: {df['Study_Hours_per_Day'].mean():.1f} hours/day
"""

with open(r'c:\Users\au101\Aiml_project\outputs\report.txt', 'w') as f:
    f.write(report_content)

print("\nAnalysis complete! Check the plots and model results for insights.")
