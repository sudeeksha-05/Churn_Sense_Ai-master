from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io, base64

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve,
    auc,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
app = Flask(__name__)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("ott_churn_12000.csv")

# Convert UUID → numeric ID
if "user_id" in df.columns:
    df["customer_id"] = pd.factorize(df["user_id"])[0] + 1000
    df.drop("user_id", axis=1, inplace=True)

if "customer_id" not in df.columns:
    df.insert(0, "customer_id", range(1000, 1000 + len(df)))

# =========================
# RETENTION ADVICE FUNCTION
# =========================
def retention_advice(prob):
    if prob > 60:
        return (
            "🔴 High Risk: Immediate action needed!\n"
            "- Offer limited-time discounts or cashback.\n"
            "- Enable auto-renew with reminders.\n"
            "- Provide premium support or dedicated account manager.\n"
            "- Personalized outreach via phone/email."
        )
    elif prob > 30:
        return (
            "🟡 Medium Risk: Engagement & incentives.\n"
            "- Send personalized content recommendations.\n"
            "- Offer loyalty points or free add-ons.\n"
            "- Send reminders about new shows.\n"
            "- Collect feedback via short surveys."
        )
    else:
        return (
            "🟢 Low Risk: Maintain satisfaction.\n"
            "- Keep users engaged with newsletters.\n"
            "- Reward loyalty with badges/referrals.\n"
            "- Highlight new content regularly."
        )

# =========================
# CATEGORICAL ENCODING
# =========================
filter_columns = {}
for col in df.select_dtypes(include="object").columns:
    filter_columns[col] = df[col].unique().tolist()

le_dict = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# =========================
# SPLIT DATA
# =========================
y = df["churn"]
X = df.drop(["churn", "customer_id"], axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# TRAIN MODEL
# =========================
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# =========================
# ROC CURVE
# =========================
y_prob = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()

img = io.BytesIO()
plt.savefig(img, format="png")
img.seek(0)
roc_url = base64.b64encode(img.getvalue()).decode()
plt.close()

# =========================
# CONFUSION MATRIX
# =========================

y_pred = model.predict(X_test)

# Model Metrics
accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)
precision = round(precision_score(y_test, y_pred) * 100, 2)
recall = round(recall_score(y_test, y_pred) * 100, 2)
f1 = round(f1_score(y_test, y_pred) * 100, 2)

cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm, cmap="Blues")

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="black"
        )

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

img_cm = io.BytesIO()
plt.savefig(img_cm, format="png")
img_cm.seek(0)

cm_url = base64.b64encode(
    img_cm.getvalue()
).decode()

plt.close()
# =========================
# HIGH RISK CUSTOMERS
# =========================
high_risk_df = df.loc[X_test.index, ["customer_id"]].copy()
high_risk_df["churn_probability"] = y_prob * 100
high_risk_df["advice"] = high_risk_df["churn_probability"].apply(retention_advice)
high_risk_df = high_risk_df.sort_values(by="churn_probability", ascending=False).head(30)

# =========================
# DASHBOARD ROUTE
# =========================
@app.route("/", methods=["GET", "POST"])
def dashboard():
    filtered_df = df.copy()

    plan = request.form.get("subscription_type")
    billing = request.form.get("billing_cycle")
    auto_renew = request.form.get("auto_renew_enabled")

    if plan:
        filtered_df = filtered_df[
            filtered_df["subscription_type"] == le_dict["subscription_type"].transform([plan])[0]
        ]

    if billing:
        filtered_df = filtered_df[
            filtered_df["billing_cycle"] == le_dict["billing_cycle"].transform([billing])[0]
        ]

    if auto_renew:
        auto_val = 1 if auto_renew.lower() == "yes" else 0
        filtered_df = filtered_df[filtered_df["auto_renew_enabled"] == auto_val]

    total_customers = len(filtered_df)
    churn_rate = round(filtered_df["churn"].mean() * 100, 2) if total_customers > 0 else 0
    avg_watch = round(filtered_df["monthly_watch_time_hours"].mean(), 2) if total_customers > 0 else 0

    return render_template(
    "dashboard.html",
    total_customers=total_customers,
    churn_rate=churn_rate,
    avg_watch=avg_watch,

    accuracy=accuracy,
    precision=precision,
    recall=recall,
    f1=f1,
    roc_auc_score=round(roc_auc * 100, 2),

    roc_url=roc_url,
    cm_url=cm_url,
    high_risk=high_risk_df.to_dict(orient="records"),

    plans=filter_columns.get("subscription_type", []),
    billings=filter_columns.get("billing_cycle", []),
    auto_renews=["Yes", "No"],
)

# =========================
# PREDICT ROUTE
# =========================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    probability = None
    risk = None
    advice = None

    categorical_columns = ['subscription_type', 'billing_cycle', 'auto_renew_enabled', 'discount_used']
    categorical_values = {}

    for col in categorical_columns:
        if col in filter_columns:
            categorical_values[col] = filter_columns[col]
        else:
            categorical_values[col] = ["Yes", "No"]

    if request.method == "POST":
        input_data = []

        for col in X.columns:
            val = request.form.get(col)

            if col in categorical_columns:
                if col in le_dict:
                    val = le_dict[col].transform([val])[0]
                else:
                    val = 1 if val.lower() == "yes" else 0
            else:
                val = float(val)

            input_data.append(val)

        input_df = pd.DataFrame([input_data], columns=X.columns)

        prob = model.predict_proba(input_df)[0][1] * 100
        probability = round(prob, 2)

        if probability > 70:
            risk = "High Risk"
        elif probability > 40:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        advice = retention_advice(probability)

    return render_template(
        "predict.html",
        columns=X.columns,
        categorical_columns=categorical_columns,
        categorical_values=categorical_values,
        probability=probability,
        risk=risk,
        advice=advice
    )

# =========================
# BULK UPLOAD ROUTE
# =========================
@app.route("/upload", methods=["GET", "POST"])
def upload():
    results = None   # ⚠️ use None not []

    if request.method == "POST":
        file = request.files.get("file")

        if file and file.filename.endswith(".csv"):
            try:
                new_df = pd.read_csv(file)

                # Ensure customer_id exists
                if "customer_id" not in new_df.columns:
                    new_df.insert(0, "customer_id", range(5000, 5000 + len(new_df)))

                customer_ids = new_df["customer_id"]

                # Encode categorical columns
                for col in le_dict:
                    if col in new_df.columns:
                        new_df[col] = new_df[col].apply(
                            lambda x: le_dict[col].transform([x])[0]
                            if x in le_dict[col].classes_
                            else 0
                        )

                # Add missing columns
                for col in X.columns:
                    if col not in new_df.columns:
                        new_df[col] = 0

                # Keep same column order
                new_df = new_df[X.columns]

                # Predict
                probs = model.predict_proba(new_df)[:, 1] * 100

                result_df = pd.DataFrame({
                    "customer_id": customer_ids,
                    "churn_probability": probs
                })

                result_df["advice"] = result_df["churn_probability"].apply(retention_advice)

                results = result_df.sort_values(
                    by="churn_probability", ascending=False
                ).head(30).to_dict(orient="records")

            except Exception as e:
                print("UPLOAD ERROR:", e)
                results = "error"

    return render_template("upload.html", results=results)
# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)
