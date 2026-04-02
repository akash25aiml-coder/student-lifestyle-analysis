# Student Lifestyle Analysis

##  Objective
Analyze how various lifestyle factors affect student academic performance (CGPA) using comprehensive data analysis and machine learning techniques.

##  Tools Used
- **Python** - Primary programming language
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computations
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical visualization
- **Scikit-learn** - Machine learning algorithms

##  Key Analysis Performed
- **Data Exploration**: Understanding dataset structure, missing values, and basic statistics
- **Correlation Analysis**: Identifying relationships between lifestyle factors and academic performance
- **Categorical Analysis**: Grouping students by sleep categories, screen time levels
- **Visualization**: Scatter plots, histograms, and correlation heatmaps
- **Predictive Modeling**: Linear regression to predict CGPA based on lifestyle factors

## Machine Learning Component
Built a Linear Regression model to predict student CGPA with 78.3% accuracy (R² score).
Features used: Study Hours, Sleep Hours, Screen Time, and Stress Level.

**Model Performance**: R² = 0.783
**Key Predictors**:
- Study Hours (positive impact)
- Sleep Hours (positive impact)
- Stress Level (negative impact)
- Screen Time (minimal impact)

##  Key Insights
- **Sleep Quality**: Students with 6-8 hours of sleep achieve highest academic performance
- **Stress Management**: High stress levels significantly reduce CGPA
- **Screen Time**: Excessive screen time negatively impacts productivity
- **Study Habits**: Consistent, moderate study hours yield best results
- **Holistic Approach**: Multiple lifestyle factors interact to affect academic success

## Project Structure
```
student-lifestyle-analysis/
│
├── data/
│   └── lifestyle_analysis.csv          # Raw dataset
│
├── notebooks/
│   └── analysis.ipynb                  # Jupyter notebook with complete analysis
│
├── src/
│   └── analysis.py                     # Python script for analysis
│
├── outputs/
│   ├── graphs/                         # Saved visualizations
│   │   ├── study_vs_cgpa.png
│   │   ├── sleep_vs_cgpa.png
│   │   ├── stress_vs_cgpa.png
│   │   │   └── correlation_heatmap.png
│   └── report.txt                      # Detailed insights report
│
├── README.md                           # Project documentation
└── requirements.txt                    # Python dependencies
```


   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```


   ```

Student Lifestyle Analysis Report

Key Findings:

1. Students who sleep around 6–8 hours generally have better CGPA compared to those with very low or very high sleep duration.

2. Higher screen time is associated with lower academic performance, indicating reduced productivity.

3. Study hours show a positive relationship with CGPA, but studying excessively does not always lead to better results.

4. Stress levels have a negative impact on academic performance. Students with higher stress tend to score lower.

5. Physical activity (gym hours) helps in reducing stress levels, which indirectly supports better academic outcomes.

Patterns Observed:

* Students with a balanced lifestyle (adequate sleep, moderate study time, low screen time) perform the best.
* Extreme habits (too much or too little of anything) negatively affect performance.
* Lifestyle factors are interconnected and collectively influence academic success.

Conclusion:

The analysis shows that maintaining a balanced daily routine is more effective than focusing on a single factor like study hours. Managing sleep, stress, and screen time together plays a key role in improving academic performance.


## 📧 Contact
For questions or collaborations, feel free to reach out!

---
*This analysis provides data-driven insights into student wellness and academic performance.*