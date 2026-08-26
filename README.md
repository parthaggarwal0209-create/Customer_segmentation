Project link:-https://customersegmentation-wmehynq2fwzaxwgbfmvkb7.streamlit.app/

# AI-Powered Customer Segmentation

An end-to-end machine learning project that segments customers based on their demographic, purchasing, and campaign behavior.

## Project Overview

This project uses K-Means clustering to group customers into meaningful segments. The resulting segments can help businesses understand customer behavior and develop targeted marketing strategies.

## Features

The project uses the following features for customer segmentation:

- Age
- Income
- Recency
- Total Spending
- Total Purchases
- Number of Web Visits per Month
- Total Campaigns Accepted

## Feature Engineering

The following features were created from the original dataset:

- `Age`
- `Total_Spending`
- `Total_Purchases`
- `Total_Campaigns_Accepted`

## Customer Segments

The K-Means model produces four customer segments:

### 0. Premium Customer
High income, high spending, frequent purchases, and strong campaign engagement.

### 1. Budget / Recent Customer
Lower income and spending but relatively recent purchasing activity.

### 2. High-Value Low-Engagement Customer
Relatively high income and spending but low campaign engagement.

### 3. At-Risk Customer
Higher recency and relatively low spending, indicating lower recent engagement.

## Machine Learning

### Algorithm

- K-Means Clustering
- StandardScaler for feature scaling

### Cluster Selection

The Elbow Method and Silhouette Score were used to evaluate different values of K.

Although K=2 produced the highest silhouette score, K=4 was selected because it provided more meaningful and actionable customer segments for marketing purposes.

## Web Application

A Streamlit web application allows a business owner to enter customer information and receive a predicted customer segment.

The application uses:

- `kmeans_model.pkl` — trained K-Means model
- `scaler.pkl` — fitted feature scaler

## Project Structure

```text
Customer_Segmentation/
│
├── app.py
├── kmeans_model.pkl
├── scaler.pkl
├── requirements.txt
├── customer_segmentation.ipynb
└── README.md
