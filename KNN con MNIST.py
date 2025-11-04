import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Cargar dataset MNIST
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
x, y = mnist.data, mnist.target
x = x / 255.0  # Normalización

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = KNeighborsClassifier()
model.fit(x_train, y_train)

# Predicción individual
muestra = x_test[0].reshape(1, -1)
y_pred = model.predict(muestra)
print('Real:', y_test[0])
print('Predicción:', y_pred)

# Métricas del modelo
y_pred_all = model.predict(x_test)
print('Accuracy:', accuracy_score(y_test, y_pred_all))
print(classification_report(y_test, y_pred_all))

# Visualización
plt.imshow(muestra.reshape(28, 28), cmap='gray')
plt.title(f"Dígito real: {y_test[0]} - Predicción: {y_pred[0]}")
plt.axis('off')
plt.show()
