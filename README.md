# smartcart-clustering
SmartCart Customer Segmentation using K-Means clustering and machine learning
# 🛒 SmartCart Customer Segmentation

An AI-powered customer segmentation system that uses **K-Means clustering** to group customers based on their purchasing behavior and characteristics.

## 🚀 Live Demo

https://smartcart-clustering-2ajztgxx5ubsegwpeexfxo.streamlit.app/

## 📌 Project Overview

SmartCart analyzes customer data and segments customers into different groups using the K-Means clustering algorithm.

The system helps identify customer groups based on factors such as:

- Income
- Recency
- Deal Purchases
- Web Purchases
- Catalog Purchases
- Store Purchases
- Web Visits
- Total Spending
- Age
- Total Children
- Education
- Living Situation

The project also provides a Streamlit web application where information about a new customer can be entered to predict their customer segment.

## 🎯 Objectives

- Analyze customer purchasing behavior
- Identify meaningful customer segments
- Apply K-Means clustering
- Visualize customer clusters
- Predict the segment of a new customer
- Provide an interactive web application

## 🧠 Machine Learning

### Algorithm Used

**K-Means Clustering**

The model divides customers into **4 clusters** based on similarities in their characteristics and purchasing behavior.

### Customer Segments

The application identifies different customer groups, including:

- High-Spending Customers
- Low-Spending Customers
- Online/Store Purchase-oriented Customers
- Other behavior-based customer segments

## 📊 Dataset

The project uses a customer dataset containing demographic and purchasing behavior information.

Dataset file:

`smartcart_customers.csv`

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook
- K-Means Clustering

## 💻 Features

### Customer Overview
Displays:

- Total number of customers
- Number of clusters
- Clustering algorithm

### Customer Cluster Distribution
Visualizes the number of customers in each cluster.

### 3D Customer Clusters
Provides an interactive visualization of the customer segments.

### Cluster Characteristics
Displays the average characteristics of each cluster.

### New Customer Prediction
Users can enter customer information and the system predicts the customer's cluster.

## 📁 Project Structure

```text
smartcart-clustering/
│
├── app.py
├── smartCart.ipynb
├── smartcart_customers.csv
├── requirements.txt
└── README.md
