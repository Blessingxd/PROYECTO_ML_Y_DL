import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

# Cargar dataset MNIST desde TensorFlow Datasets
(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True
)

# Preprocesamiento: normalizar imágenes (0 a 1)
def preprocessing(img, label):
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

train_ds = ds_train.map(preprocessing).shuffle(10000).batch(32).prefetch(1)
test_ds = ds_test.map(preprocessing).batch(32).prefetch(1)

# Mostrar ejemplos de entrenamiento
for imgs, labels in train_ds.take(1):
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(imgs[i], cmap='gray')
        plt.title("Dígito: " + str(labels[i].numpy()))
        plt.axis('off')
plt.show()

# Definición del modelo CNN
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax') 
])

model.summary()

# Compilación y entrenamiento
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_ds, epochs=5, validation_data=test_ds)

# Graficar precisión del modelo
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Precisión del Modelo (MNIST)')
plt.legend()
plt.grid()
plt.show()

# Prueba con una imagen del conjunto de test
for imgs, labels in test_ds.take(1):
    pred = model.predict(imgs)
    index = 13
    plt.imshow(imgs[index], cmap='gray')
    plt.title("Predicción: " + str(tf.argmax(pred[index]).numpy()) +
                " (Etiqueta real: " + str(labels[index].numpy()) + ")")
    plt.axis('off')
    plt.show()
