# 1. Chargement du dataset MNIST
from tensorflow.keras.datasets import mnist
from tensorflow.keras import models, layers
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Prétraitement des données

# Normalisation (0 → 1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Transformation des images (28x28 → 784)
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Encodage one-hot des labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 3. Construction du modèle MLP
model = models.Sequential([
    layers.Input(shape=(784,)),          # Couche d'entrée
    layers.Dense(128, activation='relu'), # Couche cachée 1
    layers.Dense(64, activation='relu'),  # Couche cachée 2
    layers.Dense(10, activation='softmax') # Couche de sortie
])

# 4. Compilation du modèle
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Résumé du modèle
model.summary()

# 5. Entraînement du modèle
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2  # 20% pour validation
)

# 6. Évaluation sur les données de test
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy : {test_accuracy:.4f}")

# 7. Visualisation des résultats
accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(accuracy) + 1)

# Graphique accuracy
plt.plot(epochs, accuracy, label='Train Accuracy')
plt.plot(epochs, val_accuracy, label='Validation Accuracy')
plt.title("Accuracy")
plt.legend()
plt.show()

# Graphique loss
plt.plot(epochs, loss, label='Train Loss')
plt.plot(epochs, val_loss, label='Validation Loss')
plt.title("Loss")
plt.legend()
plt.show()