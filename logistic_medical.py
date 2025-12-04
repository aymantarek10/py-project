import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1️⃣ تحميل الداتا
# -----------------------------
df = pd.read_csv("diabetes_with_names.csv")
df['Name'] = df['Name'].str.lower()  # تحويل الأسماء كلها لصغير

# -----------------------------
# 2️⃣ التعامل مع Missing Values
# -----------------------------
cols_with_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_with_missing:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# -----------------------------
# 3️⃣ إزالة Duplicates
# -----------------------------
df = df.drop_duplicates()

# -----------------------------
# 4️⃣ إزالة Outliers (Z-score)
# -----------------------------
z_scores = np.abs(stats.zscore(df.drop(columns=['Name','Outcome'])))
df = df[(z_scores < 3).all(axis=1)]

# -----------------------------
# 5️⃣ Normalization / Standardization
# -----------------------------
scaler = StandardScaler()
features = df.drop(["Outcome","Name"], axis=1)
scaled_features = scaler.fit_transform(features)
X = scaled_features
y = df["Outcome"].values.reshape(-1, 1)

# -----------------------------
# 6️⃣ تقسيم البيانات train / test
# -----------------------------
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -----------------------------
# 7️⃣ Logistic Regression Functions
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_loss(y, y_pred):
    m = len(y)
    return - (1/m) * np.sum(y*np.log(y_pred + 1e-9) + (1-y)*np.log(1 - y_pred + 1e-9))

def train_logistic_regression(X, y, lr=0.01, epochs=2000):
    m, n = X.shape
    weights = np.zeros((n, 1))
    bias = 0

    for i in range(epochs):
        z = np.dot(X, weights) + bias
        y_pred = sigmoid(z)

        dw = (1/m) * np.dot(X.T, (y_pred - y))
        db = (1/m) * np.sum(y_pred - y)

        weights -= lr * dw
        bias -= lr * db

        if i % 200 == 0:
            loss = compute_loss(y, y_pred)
            print(f"Epoch {i}: Loss = {loss:.4f}")

    return weights, bias

def predict(X, weights, bias):
    y_pred = sigmoid(np.dot(X, weights) + bias)
    return (y_pred > 0.5).astype(int)

# -----------------------------
# 8️⃣ تدريب الموديل
# -----------------------------
weights, bias = train_logistic_regression(X_train, y_train)

# -----------------------------
# 9️⃣ تقييم على Test Set
# -----------------------------
y_pred_test = predict(X_test, weights, bias)
accuracy = np.mean(y_pred_test == y_test)
print("\nTest Accuracy:", round(accuracy, 4))

# -----------------------------
# 🔟 التنبؤ باسم المريض بدون تحذيرات
# -----------------------------
while True:
    name_input = input("\nEnter patient name (or 'exit' to quit): ").strip().lower()
    if name_input == "exit":
        break
    if name_input in df['Name'].values:
        idx = np.where(df['Name'].values == name_input)[0][0]
        # نحصل على صف بيانات المريض مع أسماء الأعمدة
        patient_features = df.drop(["Outcome","Name"], axis=1).iloc[idx:idx+1]
        # نطبق الـ scaling على شكل DataFrame مع الأعمدة لتجنب التحذيرات
        patient_features_scaled = scaler.transform(patient_features)
        prediction = predict(patient_features_scaled, weights, bias)[0][0]
        print(f"{name_input.title()} is predicted to have diabetes:" , "Yes" if prediction == 1 else "No")
    else:
        print("Name not found in dataset. Try another name.")
