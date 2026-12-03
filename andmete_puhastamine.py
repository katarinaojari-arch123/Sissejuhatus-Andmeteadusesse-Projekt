import pandas as pd

# 1. Loeme andmed mällu; data.csv faili me ei kirjuta
data = pd.read_csv("data.csv")
print("Enne:", data.shape)

hinnangud = ["Inflight wifi service", "Departure/Arrival time convenient",
             "Ease of Online booking", "Gate location", "Food and drink",
             "Online boarding", "Seat comfort", "Inflight entertainment",
             "On-board service", "Leg room service", "Baggage handling",
             "Checkin service", "Cleanliness"]

# 2. Eemaldame read, kus saabumise hilinemine puudub (393 rida, ca 0,3%)
data = data.dropna(subset=["Arrival Delay in Minutes"]).copy()
data["Arrival Delay in Minutes"] = data["Arrival Delay in Minutes"].astype(int)

# 3. Hinnang 0 = "ei kohaldu / hindamata" -> puuduv väärtus.
#    Int64 lubab täisarvude veerus puuduvaid väärtusi.
#    Ridu ei kustutata.
data[hinnangud] = data[hinnangud].astype("Int64").replace(0, pd.NA)

# 4. Ühtlustame kategooriate suurtähed
data["Customer Type"] = data["Customer Type"].replace(
    {"disloyal Customer": "Disloyal Customer"})
data["Type of Travel"] = data["Type of Travel"].replace(
    {"Personal Travel": "Personal travel"})

# Suuri hilinemisi ei eemaldata: need on harvad, kuid võimalikud väärtused.

data.to_csv("data_clean.csv", index=False)
print("Pärast:", data.shape)
print("Puuduvad väärtused:")
print(data.isna().sum()[data.isna().sum() > 0])


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score

data = pd.read_csv("data_clean.csv")
y = data["satisfaction"]

booking = ["Gender", "Customer Type", "Age", "Type of Travel", "Class", "Flight Distance"]
before_boarding = ["Ease of Online booking", "Online boarding", "Checkin service",
                   "Gate location", "Departure/Arrival time convenient"]
stages = {
    "1. Booking info": booking,
    "2. + pre-flight ratings": booking + before_boarding,
    "3. + departure delay": booking + before_boarding + ["Departure Delay in Minutes"],
    "4. All data (after flight)": [c for c in data.columns if c != "satisfaction"],
}

train_idx, test_idx = train_test_split(
    data.index, test_size=0.2, stratify=y, random_state=42)

def evaluate(name, model, X):
    model.fit(X.loc[train_idx], y[train_idx])
    pred = model.predict(X.loc[test_idx])
    prob = model.predict_proba(X.loc[test_idx])[:, 1]
    return {"stage": name,
            "accuracy": accuracy_score(y[test_idx], pred),
            "ROC AUC": roc_auc_score(y[test_idx], prob),
            "dissatisfied found": recall_score(y[test_idx], pred, pos_label=False),
            "satisfied found": recall_score(y[test_idx], pred, pos_label=True)}

results = [evaluate("0. Baseline (majority class)",
                    DummyClassifier(strategy="most_frequent"), data[booking])]

for name, cols in stages.items():
    X = data[cols].copy()
    for c in X.select_dtypes(exclude="number").columns:
        X[c] = X[c].astype("category")
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype", random_state=42)
    results.append(evaluate(name, model, X))

results = pd.DataFrame(results).set_index("stage")
print(results.round(3).to_string())