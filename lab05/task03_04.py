import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics

data = pd.read_csv("telecom_churn.csv")
data.head()

X = data.drop(columns=["Churn"])
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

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

clf_dt = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=1)
clf_dt = clf_dt.fit(X_train, y_train)
y_pred_dt = clf_dt.predict(X_test)
results.append(evaluate_model("Decision Tree", y_test, y_pred_dt))

clf_rf = RandomForestClassifier(n_estimators=200, criterion="entropy", max_depth=8, random_state=1)
clf_rf = clf_rf.fit(X_train, y_train)
y_pred_rf = clf_rf.predict(X_test)
results.append(evaluate_model("Random Forest", y_test, y_pred_rf))

clf_lr = LogisticRegression(max_iter=1000, random_state=1)
clf_lr = clf_lr.fit(X_train_scaled, y_train)
y_pred_lr = clf_lr.predict(X_test_scaled)
results.append(evaluate_model("Logistic Regression", y_test, y_pred_lr))

comparison_table = pd.DataFrame(results).set_index("Model")
print("\n=== Comparative Analysis Table (Telecom Churn Dataset) ===")
print(comparison_table)

best_model = comparison_table["Accuracy"].idxmax()
print(f"\nBest performing model based on Accuracy: {best_model}")
