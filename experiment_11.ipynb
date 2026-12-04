import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from matplotlib.patches import Circle

# 1. Create Student Dataset
data = {
    'Student': ['A', 'B', 'C', 'D', 'E', 'F'],
    'StudyHours': [1, 2, 3, 8, 9, 10],
    'Marks': [30, 35, 40, 80, 85, 90]
}

df = pd.DataFrame(data)

print('Student Dataset:')
print(df)

# 2. Select Input Features
X = df[['StudyHours', 'Marks']]

# 3. Apply K-Means Clustering
kmeans = KMeans(
    n_clusters=2,
    init='random',
    random_state=42,
    n_init=10
)

df['Cluster'] = kmeans.fit_predict(X)

print('\nStudent Groups:')
print(df)

# 4. Display Final Centroids
centroids = kmeans.cluster_centers_

print('\nFinal Centroids:')
print(centroids)

# 5. Visualize Clusters with Circles
plt.figure(figsize=(9, 6))

for cluster in range(2):
    cluster_data = df[df['Cluster'] == cluster]

    plt.scatter(
        cluster_data['StudyHours'],
        cluster_data['Marks'],
        label=f'Cluster {cluster}'
    )

    center = centroids[cluster]

    plt.scatter(
        center[0],
        center[1],
        marker='X',
        s=200,
        edgecolors='black'
    )

    radius = 2

    circle = Circle(
        (center[0], center[1]),
        radius,
        fill=False,
        linestyle='--'
    )

    plt.gca().add_patch(circle)

plt.xlabel('Study Hours')
plt.ylabel('Marks')
plt.title('K-Means Clustering - Student Performance')
plt.legend()
plt.grid(True)
plt.show()
