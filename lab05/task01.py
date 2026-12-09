import pandas as pd
from sklearn.tree import DecisionTreeClassifier 
# from sklearn.ensemble import RandomForestClassifier  
from sklearn.model_selection import train_test_split  
from sklearn.preprocessing import StandardScaler
from sklearn import metrics 

data = pd.read_csv("heart_attack_prediction_dataset.csv")
data.head()


data = data.drop(columns=["Patient ID"])

data[["Systolic_BP", "Diastolic_BP"]] = data["Blood Pressure"].str.split("/", expand=True).astype(int)
data = data.drop(columns=["Blood Pressure"])

data["Diet"] = data["Diet"].map({"Unhealthy": 0, "Average": 1, "Healthy": 2})

data = pd.get_dummies(data, columns=["Sex", "Hemisphere"], drop_first=True)

data = pd.get_dummies(data, columns=["Country", "Continent"])

X = data.drop(columns=["Heart Attack Risk"]) 
y = data["Heart Attack Risk"] 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)  # 70% training and 30% test

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def evaluate_model(name, y_test, y_pred):
    accuracy = metrics.accuracy_score(y_test, y_pred)
    precision = metrics.precision_score(y_test, y_pred, zero_division=0)
    recall = metrics.recall_score(y_test, y_pred, zero_division=0)
    f1 = metrics.f1_score(y_test, y_pred, zero_division=0)

    print(f"\n--- {name} ---")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    return {"Model": name, "Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1 Score": f1}


results = []

# ---------------- Decision Tree ----------------

clf_dt = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=1)

clf_dt = clf_dt.fit(X_train, y_train)

y_pred_dt = clf_dt.predict(X_test)
results.append(evaluate_model("Decision Tree", y_test, y_pred_dt))

# ---------------- Random Forest ----------------

# clf_rf = RandomForestClassifier(n_estimators=200, criterion="entropy", max_depth=8, random_state=1)

# clf_rf = clf_rf.fit(X_train, y_train)

# y_pred_rf = clf_rf.predict(X_test)
# results.append(evaluate_model("Random Forest", y_test, y_pred_rf))

