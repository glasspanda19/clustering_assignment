import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("gym_members.csv")
X = df.drop(columns=["member_id"])

X_train, X_test = train_test_split(X, test_size=0.30, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rows = []
train_inertias = []
test_inertias = []
ks = range(1, 9)

for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(X_train_scaled)

    train_inertia = model.inertia_
    labels = model.predict(X_test_scaled)
    centers = model.cluster_centers_[labels]
    test_inertia = np.sum((X_test_scaled - centers) ** 2)

    train_inertias.append(train_inertia)
    test_inertias.append(test_inertia)
    rows.append(
        {
            "k": k,
            "train_inertia": round(train_inertia, 1),
            "test_inertia": round(test_inertia, 1),
        }
    )

print(pd.DataFrame(rows).to_string(index=False))

plt.figure()
plt.plot(list(ks), train_inertias, marker="o", label="Train inertia")
plt.plot(list(ks), test_inertias, marker="o", label="Test inertia")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.xticks(list(ks))
plt.legend()
plt.tight_layout()
plt.savefig("elbow_train_test.png")

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
kmeans.fit(X_train_scaled)

counts = pd.Series(kmeans.labels_).value_counts().sort_index()
counts.index.name = "cluster"

centers = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=X.columns,
).round(1)
centers.index.name = "cluster"
print(centers.to_string())

# Cluster 0 is the low-visit, short-tenure group, so that segment gets the credit.
CLUSTER_DECISIONS = {
    0: {"segment": "Casual newcomers", "credit": True},
    1: {"segment": "Long-term members", "credit": False},
    2: {"segment": "Frequent visitors", "credit": False},
    3: {"segment": "Class spenders", "credit": False},
}
decisions = pd.DataFrame.from_dict(CLUSTER_DECISIONS, orient="index")
decisions.index.name = "cluster"
decisions.insert(0, "count", counts)
print(decisions.to_string())


def assign_member(
    age,
    visits_per_month,
    avg_visit_minutes,
    classes_per_month,
    months_member,
    monthly_extras_spend,
):
    member = pd.DataFrame(
        [
            [
                age,
                visits_per_month,
                avg_visit_minutes,
                classes_per_month,
                months_member,
                monthly_extras_spend,
            ]
        ],
        columns=X.columns,
    )
    scaled = scaler.transform(member)
    cluster_id = int(kmeans.predict(scaled)[0])
    decision = CLUSTER_DECISIONS[cluster_id]
    return cluster_id, decision["segment"], decision["credit"]


result = assign_member(
    age=30,
    visits_per_month=4,
    avg_visit_minutes=42,
    classes_per_month=1,
    months_member=5,
    monthly_extras_spend=10,
)
print(result)


def monthly_net(receives_credit, monthly_extras_spend):
    if not receives_credit:
        return 0
    if monthly_extras_spend < 20:
        return 5
    return -10


df["cluster"] = kmeans.predict(scaler.transform(df[X.columns]))

baseline_total = sum(
    monthly_net(True, spend) for spend in df["monthly_extras_spend"]
)
v1_total = sum(
    monthly_net(CLUSTER_DECISIONS[int(cluster)]["credit"], spend)
    for cluster, spend in zip(df["cluster"], df["monthly_extras_spend"])
)
lift = v1_total - baseline_total

print(f"Baseline total monthly net: ${baseline_total}")
print(f"v1 total monthly net: ${v1_total}")
print(f"Lift (v1 - Baseline): ${lift}")
