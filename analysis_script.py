import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
import os

# Set plotting style
sns.set(style="whitegrid")

def run_analysis():
    print("--- Phase 1: Data Cleaning & Preprocessing ---")
    df = pd.read_csv('weatherHistory.csv')
    
    # 1. Handle Missing Values
    print(f"Initial missing values:\n{df.isnull().sum()}")
    # Filling 'Precip Type' with 'unknown'
    df['Precip Type'] = df['Precip Type'].fillna('unknown')
    
    # 2. Remove Duplicates
    initial_len = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Removed {initial_len - len(df)} duplicate rows.")
    
    # 3. Convert Dates
    df['Formatted Date'] = pd.to_datetime(df['Formatted Date'], utc=True)
    
    # 4. Handle Outliers (IQR Method for Temperature)
    Q1 = df['Temperature (C)'].quantile(0.25)
    Q3 = df['Temperature (C)'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df['Temperature (C)'] < lower_bound) | (df['Temperature (C)'] > upper_bound)]
    print(f"Detected {len(outliers)} outliers in Temperature.")
    # We keep outliers for weather as they can be real extreme events, but we document them.
    
    print("\n--- Phase 2: Exploratory Data Analysis ---")
    stats_summary = df.describe()
    print("Descriptive Statistics:\n", stats_summary)
    
    # Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['Loud Cover']) # Loud Cover is all zeros usually
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.savefig('correlation_heatmap.png')
    plt.close()
    
    print("\n--- Phase 3: Probability & Random Variables ---")
    # Probability of Rain
    prob_rain = (df['Precip Type'] == 'rain').mean()
    print(f"Probability of rain: {prob_rain:.4f}")
    
    # Normal Distribution Fit for Temperature
    mu, std = stats.norm.fit(df['Temperature (C)'])
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Temperature (C)'], kde=True, stat="density", linewidth=0)
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = stats.norm.pdf(x, mu, std)
    plt.plot(x, p, 'k', linewidth=2)
    plt.title(f"Temperature Distribution (mu={mu:.2f}, std={std:.2f})")
    plt.savefig('temperature_distribution.png')
    plt.close()
    
    print("\n--- Phase 4: Statistical Inference ---")
    # CLT Demonstration
    sample_means = []
    for _ in range(1000):
        sample = df['Temperature (C)'].sample(30).mean()
        sample_means.append(sample)
    
    plt.figure(figsize=(10, 6))
    sns.histplot(sample_means, kde=True)
    plt.title("Sampling Distribution of the Mean (CLT)")
    plt.savefig('clt_demonstration.png')
    plt.close()
    
    # Confidence Interval
    ci = stats.t.interval(0.95, len(df['Temperature (C)'])-1, loc=np.mean(df['Temperature (C)']), scale=stats.sem(df['Temperature (C)']))
    print(f"95% Confidence Interval for Temperature Mean: {ci}")
    
    print("\n--- Phase 5: Regression Analysis ---")
    # Predicting Apparent Temperature using Temperature and Humidity
    X = df[['Temperature (C)', 'Humidity']]
    y = df['Apparent Temperature (C)']
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    print(model.summary())
    
    # Residual Analysis
    plt.figure(figsize=(10, 6))
    sns.residplot(x=model.fittedvalues, y=model.resid, lowess=True)
    plt.xlabel("Fitted Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.savefig('residual_plot.png')
    plt.close()
    
    print("\n--- Phase 6: Model Evaluation ---")
    y_pred = model.predict(X)
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    print(f"MSE: {mse:.4f}")
    print(f"R-squared: {r2:.4f}")

if __name__ == "__main__":
    run_analysis()
