
# 1. Load dataset
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras import models, layers, optimizers
import matplotlib.pyplot as plt

boston = fetch_openml(name="boston", version=1, as_frame=True)

X = boston.data
y = boston.target.astype(float)

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Standardization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Build MLP model
model = models.Sequential([
    layers.Input(shape=(13,)),            # Entrée
    layers.Dense(64, activation='relu'),   # Hidden 1
    layers.Dense(32, activation='relu'),   # Hidden 2
    layers.Dense(1)                        # Output (régression)
])

model.compile(
    optimizer=optimizers.Adam(),
    loss='mean_squared_error',
    metrics=['mae']
)

model.summary()

# 5. Train model
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 6. Evaluation
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MSE :", mse)
print("RMSE :", rmse)

# 7. Visualization
mae = history.history['mae']
val_mae = history.history['val_mae']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(mae) + 1)

plt.plot(epochs, mae, label='Train MAE')
plt.plot(epochs, val_mae, label='Validation MAE')
plt.title("MAE")
plt.legend()
plt.show()

plt.plot(epochs, loss, label='Train Loss')
plt.plot(epochs, val_loss, label='Validation Loss')
plt.title("Loss")
plt.legend()
plt.show()