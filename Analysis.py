# ============================================================
# COPILOT PROMPT:
# Scrape, clean, and analyze semi-structured HTML data for AI treatment effect
# ============================================================

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt

# -------------------------------
# 1. SCRAPE DATA
# -------------------------------
url = "https://bana290-assignment2.netlify.app/"

response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

rows = []
for row in soup.find_all("tr"):
    cols = [col.text.strip() for col in row.find_all("td")]
    if cols:
        rows.append(cols)

print("Rows scraped:", len(rows))
df = pd.DataFrame(rows)

# Save raw data
df.to_csv("data_raw.csv", index=False)


# ============================================================
# COPILOT PROMPT:
# Clean messy dataset: fix headers, treatment labels, numeric fields, and timestamps
# ============================================================

# Fix column headers
df.columns = df.iloc[0]
df = df[1:]

# -------------------------------
# Treatment Mapping
# -------------------------------

treatment_keywords = ["AI Extract", "Assist-On", "Treatment"]
control_keywords = ["Manual Entry", "Control", "None"]

def map_treatment(val):
    if isinstance(val, str):
        if any(k.lower() in val.lower() for k in treatment_keywords):
            return 1
        elif any(k.lower() in val.lower() for k in control_keywords):
            return 0
    return None

df["treatment"] = df["TREATMENT"].apply(map_treatment)
# -------------------------------
# Numeric Cleaning using regex
# -------------------------------

def extract_number(text):
    if isinstance(text, str):
        cleaned = re.sub(r"[^\d.]", "", text)
        return float(cleaned) if cleaned != "" else None
    return None

df["years_experience"] = df["YEARS_EXPERIENCE"].apply(extract_number)
df["tasks_completed"] = df["TASKS_COMPLETED"].apply(extract_number)
df["error_rate"] = df["ERROR_RATE"].apply(extract_number)
df["baseline_tasks"] = df["BASELINE_TASKS_PER_HOUR"].apply(extract_number)

# -------------------------------
# Datetime Cleaning
# -------------------------------

df["shift_start"] = pd.to_datetime(df["SHIFT_START"], errors='coerce')
df["shift_end"] = pd.to_datetime(df["SHIFT_END"], errors='coerce')

df["shift_duration"] = (df["shift_end"] - df["shift_start"]).dt.total_seconds() / 3600

# -------------------------------
# Drop bad rows
# -------------------------------

df = df.dropna(subset=["treatment", "tasks_completed", "error_rate"])

# -------------------------------
# Save cleaned data
# -------------------------------

df.to_csv("data_clean.csv", index=False)

print("Cleaning complete. Clean dataset saved as data_clean.csv")
print("Cleaning step completed")
# ============================================================
# COPILOT PROMPT:
# Perform balance test, t-tests, and estimate ATE for productivity and quality
# ============================================================

from scipy.stats import ttest_ind
import matplotlib.pyplot as plt

# Split groups
treat = df[df["treatment"] == 1]
control = df[df["treatment"] == 0]

# -------------------------------
# Balance Test (means comparison)
# -------------------------------
print("\nBalance Test (Means):")
print(df.groupby("treatment")[["years_experience", "baseline_tasks"]].mean())

# -------------------------------
# T-tests (Ignorability)
# -------------------------------
print("\nT-test: Years of Experience")
print(ttest_ind(treat["years_experience"], control["years_experience"]))

print("\nT-test: Baseline Tasks")
print(ttest_ind(treat["baseline_tasks"], control["baseline_tasks"]))

# -------------------------------
# ATE Calculation
# -------------------------------
ate_productivity = treat["tasks_completed"].mean() - control["tasks_completed"].mean()
ate_quality = treat["error_rate"].mean() - control["error_rate"].mean()

print("\nATE Results:")
print("ATE Productivity (Tasks):", ate_productivity)
print("ATE Error Rate:", ate_quality)

# -------------------------------
# Visualization (for report)
# -------------------------------
plt.figure()
df.boxplot(column="tasks_completed", by="treatment")
plt.title("Productivity by Treatment")
plt.suptitle("")
plt.savefig("productivity.png")

print("\nAnalysis complete. Plot saved as productivity.png")