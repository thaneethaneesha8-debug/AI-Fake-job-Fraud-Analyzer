 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_jobs.csv")

sns.set_style("whitegrid")

# GRAPH 1: Genuine vs Fake Jobs
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="fraudulent")
plt.title("Genuine vs Fake Job Postings")
plt.xlabel("0 = Genuine, 1 = Fake")
plt.ylabel("Number of Jobs")
plt.tight_layout()
plt.savefig("images/job_distribution.png")
plt.close()


# GRAPH 2: Fraud Percentage
fraud_counts = df["fraudulent"].value_counts().sort_index()

plt.figure(figsize=(6, 6))
plt.pie(
    fraud_counts,
    labels=["Genuine Jobs", "Fake Jobs"],
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Fake Job Posting Percentage")
plt.tight_layout()
plt.savefig("images/fraud_percentage.png")
plt.close()


# GRAPH 3: Employment Type Analysis
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="employment_type",
    hue="fraudulent"
)
plt.title("Employment Type vs Fraud")
plt.xlabel("Employment Type")
plt.ylabel("Number of Jobs")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("images/employment_analysis.png")
plt.close()


print("All three graphs saved successfully!")
print("\nFraud Distribution:")
print(df["fraudulent"].value_counts())
