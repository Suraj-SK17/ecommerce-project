import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv("data.csv", encoding='ISO-8859-1')

# ----------------------------
# DATA CLEANING
# ----------------------------
df.dropna(inplace=True)
df = df[df['Quantity'] > 0]
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# ----------------------------
# FEATURE ENGINEERING
# ----------------------------
df['Revenue'] = df['Quantity'] * df['UnitPrice']
df['Month'] = df['InvoiceDate'].dt.to_period('M')

# ----------------------------
# BASIC BUSINESS METRICS
# ----------------------------
print("Total Revenue:", df['Revenue'].sum())
print("Total Orders:", len(df))
print("Unique Customers:", df['CustomerID'].nunique())

print("\nTop 5 Customers:")
print(df.groupby('CustomerID')['Revenue'].sum().sort_values(ascending=False).head())

# ----------------------------
# SALES TREND ANALYSIS
# ----------------------------
monthly_sales = df.groupby('Month')['Revenue'].sum()

plt.figure(figsize=(10,5))
monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ----------------------------
# COHORT ANALYSIS
# ----------------------------
df['InvoiceMonth'] = df['InvoiceDate'].dt.to_period('M')

cohort = df.groupby('CustomerID')['InvoiceMonth'].min()
df['CohortMonth'] = df['CustomerID'].map(cohort)

df['CohortIndex'] = (df['InvoiceMonth'] - df['CohortMonth']).apply(lambda x: x.n)

cohort_data = df.groupby(['CohortMonth', 'CohortIndex'])['CustomerID'].nunique()
cohort_table = cohort_data.unstack()

retention = cohort_table.divide(cohort_table.iloc[:, 0], axis=0)

plt.figure(figsize=(12,6))
sns.heatmap(retention, annot=True, fmt=".0%", cmap="coolwarm")
plt.title("Customer Retention Cohort Analysis")
plt.xlabel("Months Since First Purchase")
plt.ylabel("Cohort Month")
plt.show()

# ----------------------------
# AI MODEL (LINEAR REGRESSION)
# ----------------------------
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

X = df[['Quantity', 'UnitPrice']]
y = df['Revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Model evaluation
mae = mean_absolute_error(y_test, y_pred)

print("\nAI MODEL RESULTS")
print("Mean Absolute Error:", mae)

# Example prediction
sample = pd.DataFrame([[5, 200]], columns=['Quantity', 'UnitPrice'])
prediction = model.predict(sample)

print("\nPredicted Revenue for Quantity=5, Price=200:", prediction[0])

print("\nAI Model Ready!")