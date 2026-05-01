# 1. Chargement du dataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import models, layers
import matplotlib.pyplot as plt

data = load_breast_cancer()
X = data.data       # 30 features
y = data.target     # 0 = bénin, 1 = malin

# 2. Split train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Normalisation (TRÈS IMPORTANT pour MLP)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Construction du modèle MLP
model = models.Sequential([
    layers.Input(shape=(30,)),            # Entrée
    layers.Dense(64, activation='relu'),  # Hidden 1
    layers.Dense(32, activation='relu'),  # Hidden 2
    layers.Dense(1, activation='sigmoid') # Sortie binaire
])

# 5. Compilation
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 6. Entraînement
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# 7. Évaluation
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy : {test_acc:.4f}")

# 8. Visualisation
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