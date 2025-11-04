from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Cargar dataset MNIST
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
x, y = mnist.data, mnist.target
x = x / 255.0

# Escalado y división de datos
scaler = StandardScaler()
x = scaler.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Entrenamiento del árbol de decisión
model = DecisionTreeClassifier(max_depth=20)
model.fit(x_train, y_train)

# Evaluación
y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Visualizar un dígito de ejemplo
plt.imshow(x_test[0].reshape(28, 28), cmap='gray')
plt.title(f"Dígito real: {y_test[0]} - Predicción: {model.predict([x_test[0]])[0]}")
plt.axis('off')
plt.show()
