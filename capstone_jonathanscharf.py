"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Jonathan Scharf
Date:   December 6, 2026

Business Questions:
  1. How does the default rate change as credit scores fall, and do lower-score borrowers still earn the bank a profit on average?
  2. Which industries make the bank the most profit per loan, and is that because they default less often?
  3. Do larger loans default more often than smaller ones, and do they account for most of the bank's losses?

AI Disclosure: AI tools were used to help with some coding syntax and to draft and polish parts of this presentation and its visuals. 
               All data cleaning, analysis logic, statistical calculations, charts, and analytical conclusions were verified and authored by me.
"""

from matplotlib.ticker import FuncFormatter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# ── 1. LOAD ───────────────────────────────────────────────────
# Load the raw data and look at it before changing anything
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# -- M13: DATA QUALITY ISSUES (raw: 5,000 rows x 11 columns) --
# 1. Blank cells: Region (128), Credit Score (91), Application Date (30)
# 2. Wrong types: Loan Amount and Profit are text because of "$" and ","
#    Application Date is text, not a date.
# 3. Weird numbers: Employees has 9,999, which looks fake.
#    Employees of 0 is okay (some businesses have no workers).
# 4. Duplicates: 40 rows are exact copies.
# 5. Industry names: there are 40+ spellings instead of 8
#    (different capitals, extra spaces, typos like "Resturants")
#    Region and Loan Status are fine.

# ── 2. CLEAN ──────────────────────────────────────────────────
# Column names: lowercase with underscores so they are easier to type
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: a loan can't be placed in time without an application date
df = df.dropna(subset=["application_date"])

# Dates: most parse directly. Recover the other real formats (MM/DD/YYYY and "March 29 2025") 
# Junk like "TBD" and impossible dates like 2025-13-01 stay NaT because there is no real date to recover
raw_dates = df["application_date"].copy()
d1 = pd.to_datetime(raw_dates, errors="coerce")
d2 = pd.to_datetime(raw_dates, format="%m/%d/%Y", errors="coerce")
d3 = pd.to_datetime(raw_dates, format="%B %d %Y", errors="coerce")
df["application_date"] = d1.fillna(d2).fillna(d3)
print("NaT count:", df["application_date"].isna().sum())

# Money: loan_amount and profit are text because of $ and ,
# Remove them and convert to numbers
# Fix loan_amount: strip "$" and ",", convert to float
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: strip "$" and ",", convert to float 
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Negative profit: kept on purpose. Only Default loans have negative profit (money lost)  
# Reason: negative profit is money lost on a defaulted loan, and those losses are important to this dataset
# Only Default loans are negative
print(df.groupby("loan_status")["profit"].agg(["count", "min", "max"]))

# Remove impossible values that describe() reveals
# Reason: 9,999 employees is a placeholder someone typed, not a real business
df = df[df["employees"] != 9999]

# Fill missing credit_score with median (about 2% of rows, aggregate impact minimal)
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing region with "Unknown" so the loans stay in the data
df["region"] = df["region"].fillna("Unknown")

# Industry typos: fix capitals and spaces first, then the two misspellings that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print(df["industry"].value_counts())

# Remove duplicates: 40 rows were exact copies of the same loan
df = df.drop_duplicates()
print("Clean shape:", df.shape)
print(df.isnull().sum())

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")


# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# ---- Question 1 ----
# credit_band: groups scores into standard FICO-style ranges so default rate
# can be compared across them
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[300, 580, 670, 740, 800, 851],
    labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)",
            "Very Good (740-799)", "Exceptional (800+)"],
    right=False,
)

# is_default: 1 if the loan defaulted, 0 if not, so the average is the default rate
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# ---- Question 3 ----
# loan_size_band: groups loan amounts into dollar ranges so default rate and
# losses can be compared across loan sizes
df["loan_size_band"] = pd.cut(
    df["loan_amount"],
    bins=[0, 50000, 100000, 200000, 500001],
    labels=["Under $50K", "\\$50K-\\$99K", "\\$100K-\\$199K", "$200K+"],
    right=False,
)

# loss: dollars lost on a loan. It is 0 if the loan did not lose money
df["loss"] = (-df["profit"]).clip(lower=0)

print(f"── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────")
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTotal profit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

print(f"── 5. BUSINESS QUESTION 1 ────────────────────────────────────")
# 1. How does the default rate change as credit scores fall, and do lower-score 
#    borrowers still earn the bank a profit on average?
# "Default rate" is the share of loans with loan_status == "Default"
# Note: about 2% of credit scores were filled with the median during cleaning,
# and "Current" loans may still default later, so this is the rate so far.

# ---- Analysis Code ----
by_band = df.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    avg_profit=("profit", "mean"),
)
by_band["default_rate"] = by_band["default_rate"] * 100
print(by_band.round(2))
band_df = by_band.reset_index()

# ---- Chart Code ----
plt.figure(figsize=(12, 5))

ax1 =plt.subplot(1, 2, 1)
sns.barplot(data=band_df, x="credit_band", y="default_rate")
ax1.bar_label(ax1.containers[0], fmt="%.1f%%", padding=3)   # number above each bar
ax1.margins(y=0.12)
plt.title("Default Rate by Credit Score Band")
plt.xlabel("Credit score band")
plt.ylabel("Default rate (% of loans)")
plt.xticks(rotation=30)

ax2 = plt.subplot(1, 2, 2)
sns.barplot(data=band_df, x="credit_band", y="avg_profit", ax=ax2)
ax2.bar_label(
    ax2.containers[0],
    labels=[f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}" for v in band_df["avg_profit"]],
    padding=3,
)
ax2.margins(y=0.15)
ax2.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"-{abs(x):,.0f}" if x < 0 else f"{x:,.0f}")
)
plt.title("Average Profit per Loan by Credit Score Band")
plt.xlabel("Credit score band")
plt.ylabel("Average profit per loan ($)")
plt.xticks(rotation=30)


plt.tight_layout()
plt.savefig("charts/q1_credit_default_profit.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The default rate rises as credit scores fall, with 27.2% of loans
# defaulting in the lowest band. The lower bands do not earn the bank a profit
# on average: Poor loses $2,463.42 per loan and Fair loses $2,958.24.

print(f"── 6. BUSINESS QUESTION 2 ────────────────────────────────────")
# 2. Which industries make the bank the most profit per loan, and is that because they default less often?

# ---- Analysis Code ----
by_industry = df.groupby("industry").agg(
    loans=("loan_id", "count"),
    avg_profit=("profit", "mean"),
    default_rate=("is_default", "mean"),
).sort_values("avg_profit", ascending=False)
by_industry["default_rate"] = by_industry["default_rate"] * 100
print(by_industry.round(2))

industry_df = by_industry.reset_index()

# ---- Chart Code ----
plt.figure(figsize=(12, 5))


ax1 = plt.subplot(1, 2, 1)
sns.barplot(data=industry_df, y="industry", x="avg_profit", ax=ax1)
ax1.bar_label(ax1.containers[0], labels=[f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}" for v in industry_df["avg_profit"]], padding=3)
ax1.margins(x=0.2)
plt.title("Average Profit per Loan by Industry")
plt.xlabel("Average profit per loan ($)")
plt.ylabel("Industry")
ax1.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"-{abs(x):,.0f}" if x < 0 else f"{x:,.0f}")
)

ax2 = plt.subplot(1, 2, 2)
sns.barplot(data=industry_df, y="industry", x="default_rate", ax=ax2)
ax2.bar_label(ax2.containers[0], fmt="%.1f%%", padding=3)
ax2.margins(x=0.12)
plt.title("Default Rate by Industry")
plt.xlabel("Default rate (% of loans)")
plt.ylabel("Industry")

plt.tight_layout()
plt.savefig("charts/q2_industry_profit_default.png", dpi=150, bbox_inches="tight")
plt.show()

# Findings: The industry with the highest average profit per loan is Technology with it being $3,225.31. 
# There is a correlation between Default Rate and Average Profit per Loan: the industries with the lowest default rate
# (Technology, Healthcare, and Personal Services) are also the industries with the highest average profit per loan, with an average of $2,678.19.

print(f"── 7. BUSINESS QUESTION 3 ────────────────────────────────────")
# Do larger loans default more often than smaller ones, and do they account for most of the bank's losses?
# "Default rate" is the share of loans with loan_status == "Default"
# "Losses" are the dollars lost on loans with negative profit

# ---- Analysis Code ----
by_size = df.groupby("loan_size_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    total_loss=("loss", "sum"),
)
by_size["default_rate"] = by_size["default_rate"] * 100
by_size["share_of_loans"] = by_size["loans"] / by_size["loans"].sum() * 100
by_size["share_of_losses"] = by_size["total_loss"] / by_size["total_loss"].sum() * 100
print(by_size.round(2))

size_df = by_size.reset_index()

# --- Chart Code ----
share_df = size_df.melt(
    id_vars="loan_size_band",
    value_vars=["share_of_loans", "share_of_losses"],
    var_name="measure",
    value_name="percent",
)

plt.figure(figsize=(12, 5))

ax1 =plt.subplot(1, 2, 1)
sns.barplot(data=size_df, x="loan_size_band", y="default_rate", ax=ax1)
ax1.bar_label(ax1.containers[0], fmt="%.1f%%", padding=3)
ax1.margins(y=0.12)
plt.title("Default Rate by Loan Size")
plt.xlabel("Loan size band")
plt.ylabel("Default rate (% of loans)")

ax2 = plt.subplot(1, 2, 2)
sns.barplot(data=share_df, x="loan_size_band", y="percent", hue="measure", ax=ax2)
for container in ax2.containers:
    ax2.bar_label(container, fmt="%.1f%%", padding=2, fontsize=8)
ax2.margins(y=0.12)
plt.title("Share of Loans vs. Share of Losses by Loan Size")
plt.xlabel("Loan size band")
plt.ylabel("Percent of total (%)")
plt.legend(title="")

plt.tight_layout()
plt.savefig("charts/q3_loan_size_default_losses.png", dpi=150, bbox_inches="tight")
plt.show()

# Findings: No, larger loans do not default more often than smaller ones. 
# Actually, default rates decrease slightly as loan size grows, dropping 
# from 11.10% for loans under $50K down to 9.72% for loans of $200K+. 
# However, larger loans do account for most of the bank's financial losses, 
# as loans of $100K or more make up only 36.59% of total loans yet cause 65.66% of all dollar losses.

