# 📊 Customer Segmentation & Churn Prediction Engine

An end-to-end Machine Learning pipeline that combines Unsupervised Learning (Customer Segmentation) and Supervised Learning (Churn Prediction) with a fully interactive Streamlit UI. 

##  Project Overview
This project transforms raw transactional data into actionable business intelligence. It groups customers based on their purchasing behavior and predicts the likelihood of active customers churning in the future.

* **Heuristics + AI:** Implements a hybrid approach where business rules (>90 days inactivity = Churned) filter out definitive cases, while an AI engine predicts future risks for currently active customers.
* **High Recall Churn Model:** Tuned an XGBoost classifier to prioritize minority class detection, achieving an **88% Recall** for the churned class to maximize business retention efforts.

##  Tech Stack
* **Data Processing & Engineering:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (K-Means, StandardScaler), XGBoost (Hyperparameter Tuned)
* **Web UI/Dashboard:** Streamlit (with custom CSS styling)

##  Core Features Engineered
Beyond basic RFM (Recency, Frequency, Monetary), the model leverages advanced custom features:
* `Average_Order_Value`
* `Total_Items_Bought`
* `Customer_Lifespan`

##  How to Run Locally
1. Clone this repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt