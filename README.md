# 🚀 Churn Sense AI

Churn Sense AI is a **machine learning-based web application** that predicts customer churn using historical data. It helps businesses identify customers who are likely to leave and take proactive actions to retain them.

---

## 🌐 Live Demo
👉 **Access the deployed app on Render:**  
https://churn-sense-ai.onrender.com
---

## 🔍 Features
- 📊 Predict customer churn using ML model  
- 📁 Upload CSV dataset for bulk predictions  
- 📈 View dashboard with results  
- 💻 Simple and clean UI (HTML, CSS)  
- ⚡ Fast deployment using Render  

---

## 🛠 Technologies Used
- **Backend:** Python (Flask)  
- **Machine Learning:** Random Forest Algorithm  
- **Frontend:** HTML, CSS  
- **Deployment:** Render  

---

## ⚙️ Installation (Local Setup)

1. Clone the repository:
```bash
git clone https://github.com/your-username/churn-sense-ai.git
cd churn-sense-ai

Install dependencies:
pip install -r requirements.txt

Run the application:
python app.py

Open in browser:
http://127.0.0.1:5000/

📦 requirements.txt
flask
pandas
scikit-learn
matplotlib
gunicorn

📊 Dataset
OTT Churn Dataset (~12,000 records)
Used for training and testing churn prediction model

📁 Project Structure
ChurnSenseAI/
│── app.py
│── dataset.csv
│── requirements.txt
│── templates/
│   ├── dashboard.html
│   ├── predict.html
│   └── upload.html

🚀 Deployment (Render)
Push your code to GitHub
Go to Render Dashboard
Create a New Web Service
Connect your GitHub repository

Build Command:
pip install -r requirements.txt

Start Command:
gunicorn app:app

📌 Future Enhancements
Add user authentication
Improve UI with charts and analytics
Deploy with Docker
Add more ML models for comparison


🔥 Note
Render free tier apps may take 30–60 seconds to load initially due to cold start.
