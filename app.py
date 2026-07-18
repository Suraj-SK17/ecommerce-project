import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# ----------------------------
# TITLE
# ----------------------------
st.title("E-Commerce Sales Dashboard with AI Prediction")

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
# KPI METRICS
# ----------------------------
st.subheader("Key Business Metrics")

st.write("💰 Total Revenue:", round(df['Revenue'].sum(), 2))
st.write("📦 Total Orders:", len(df))
st.write("👥 Unique Customers:", df['CustomerID'].nunique())

# ----------------------------
# SALES TREND
# ----------------------------
st.subheader("📈 Monthly Sales Trend")

monthly_sales = df.groupby('Month')['Revenue'].sum()

fig, ax = plt.subplots()
monthly_sales.plot(ax=ax)
ax.set_title("Monthly Sales Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue")

st.pyplot(fig)

# ----------------------------
# COHORT ANALYSIS
# ----------------------------
st.subheader("🔥 Customer Retention Cohort Analysis")

df['InvoiceMonth'] = df['InvoiceDate'].dt.to_period('M')
cohort = df.groupby('CustomerID')['InvoiceMonth'].min()
df['CohortMonth'] = df['CustomerID'].map(cohort)

df['CohortIndex'] = (df['InvoiceMonth'] - df['CohortMonth']).apply(lambda x: x.n)

cohort_data = df.groupby(['CohortMonth', 'CohortIndex'])['CustomerID'].nunique()
cohort_table = cohort_data.unstack()

retention = cohort_table.divide(cohort_table.iloc[:, 0], axis=0)

fig2, ax2 = plt.subplots(figsize=(10,5))
sns.heatmap(retention, annot=True, fmt=".0%", ax=ax2)

st.pyplot(fig2)

# ----------------------------
# AI MODEL
# ----------------------------
st.subheader("🤖 Revenue Prediction")

X = df[['Quantity', 'UnitPrice']]
y = df['Revenue']

model = LinearRegression()
model.fit(X, y)

qty = st.number_input("Enter Quantity", value=5)
price = st.number_input("Enter Unit Price", value=200)

sample = pd.DataFrame([[qty, price]], columns=['Quantity', 'UnitPrice'])
prediction = model.predict(sample)

st.success(f"Predicted Revenue: {round(prediction[0], 2)}")