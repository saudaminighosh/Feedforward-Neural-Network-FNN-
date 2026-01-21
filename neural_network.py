# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# --------------------------------
# Load dataset
# --------------------------------
data = pd.read_csv("dataset.csv")

X = data[['Hours_Studied', 'Attendance']].values
y = data['Result'].values

# --------------------------------
# Build Neural Network
# --------------------------------
model = Sequential()

# Input layer + Hidden layer
model.add(Dense(8, activation='relu', input_shape=(2,)))

# Hidden layer
model.add(Dense(4, activation='relu'))

# Output layer
model.add(Dense(1, activation='sigmoid'))

# --------------------------------
# Compile the model
# --------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --------------------------------
# Train the model
# --------------------------------
history = model.fit(
    X, y,
    epochs=100,
    batch_size=1,
    verbose=1
)

# --------------------------------
# Evaluate the model
# --------------------------------
loss, accuracy = model.evaluate(X, y)
print(f"Accuracy: {accuracy * 100:.2f}%")

# --------------------------------
# Make predictions
# --------------------------------
test_data = np.array([[4, 68]])  # 4 hours studied, 68% attendance
prediction = model.predict(test_data)

print("Prediction Probability:", prediction)
print("Pass" if prediction > 0.5 else "Fail")

# --------------------------------
# Plot training accuracy
# --------------------------------
plt.plot(history.history['accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()