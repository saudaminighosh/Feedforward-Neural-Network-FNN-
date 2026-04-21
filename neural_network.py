# Import required libraries
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# --------------------------------
# Load dataset
# --------------------------------
data = pd.read_csv("dataset.csv")

X = data[['Hours_Studied', 'Attendance']].values
y = data['Result'].values

# Convert to PyTorch tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1, 1)  # reshape to column

# --------------------------------
# Build Neural Network
# --------------------------------
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

model = NeuralNet()

# --------------------------------
# Loss and Optimizer
# --------------------------------
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# --------------------------------
# Train the model
# --------------------------------
epochs = 100
accuracy_list = []

for epoch in range(epochs):
    model.train()

    optimizer.zero_grad()

    outputs = model(X)
    loss = criterion(outputs, y)

    loss.backward()
    optimizer.step()

    # Calculate accuracy
    predicted = (outputs > 0.5).float()
    accuracy = (predicted == y).sum().item() / y.size(0)
    accuracy_list.append(accuracy)

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}")

# --------------------------------
# Evaluate the model
# --------------------------------
model.eval()
with torch.no_grad():
    outputs = model(X)
    predicted = (outputs > 0.5).float()
    accuracy = (predicted == y).sum().item() / y.size(0)

print(f"Accuracy: {accuracy * 100:.2f}%")

# --------------------------------
# Make predictions
# --------------------------------
test_data = torch.tensor([[4, 68]], dtype=torch.float32)

with torch.no_grad():
    prediction = model(test_data)

print("Prediction Probability:", prediction.item())
print("Pass" if prediction.item() > 0.5 else "Fail")

# --------------------------------
# Plot training accuracy
# --------------------------------
plt.plot(accuracy_list)
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()
