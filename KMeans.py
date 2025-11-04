from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

iris = load_iris()
data = pd.DataFrame(iris.data, columns=iris.feature_names)
x = np.array(data[['sepal length (cm)', 'sepal width (cm)']])
model = KMeans(n_clusters=3, random_state=42)
model.fit(x)

centers = model.cluster_centers_
labels = model.labels_

plt.scatter(x[:, 0], x[:, 1], c=labels)
plt.scatter(centers[:, 0], centers[:, 1], marker='x', color='black')
plt.title("Clustering KMeans - Iris")
plt.xlabel("Largo del sépalo")
plt.ylabel("Ancho del sépalo")
plt.show()
