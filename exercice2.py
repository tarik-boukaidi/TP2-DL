
# 1. Chargement du dataset
from tensorflow.keras.datasets import cifar10
from tensorflow.keras import models, layers
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# 2. Prétraitement

# Normalisation
x_train = x_train / 255.0
x_test = x_test / 255.0

# Transformation (32x32x3 → 3072)
x_train = x_train.reshape(-1, 3072)
x_test = x_test.reshape(-1, 3072)

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 3. Modèle MLP
model = models.Sequential([
    layers.Input(shape=(3072,)),          # Entrée
    layers.Dense(512, activation='relu'),  # Hidden 1
    layers.Dense(256, activation='relu'),  # Hidden 2
    layers.Dense(10, activation='softmax')  # Sortie
])

# 4. Compilation
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 5. Entraînement
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)

# 6. Évaluation
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy : {test_acc:.4f}")

# 7. Visualisation
accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(accuracy) + 1)

plt.plot(epochs, accuracy, label='Train Accuracy')
plt.plot(epochs, val_accuracy, label='Validation Accuracy')
plt.title("Accuracy")
plt.legend()
plt.show()

plt.plot(epochs, loss, label='Train Loss')
plt.plot(epochs, val_loss, label='Validation Loss')
plt.title("Loss")
plt.legend()
plt.show()