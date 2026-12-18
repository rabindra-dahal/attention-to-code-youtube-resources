import torch
import torch.nn as nn
import torch.optim as optim

# 1. Generate synthetic binary classification data
torch.manual_seed(42)
X = torch.randn(200, 2)  # 200 samples, 2 features
true_weights = torch.tensor([[2.0], [-3.0]])
true_bias = 0.5

logits = torch.matmul(X, true_weights) + true_bias
y = torch.gt(logits, 0).float()  # Convert True/False to 1.0 / 0.0

# 2. Define the Logistic Regression Model
class LogisticRegressionModel(nn.Module):
    def __init__(self):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(in_features=2, out_features=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        z = self.linear(x)
        y_pred = self.sigmoid(z)
        return y_pred

# 3. Instantiate model
model = LogisticRegressionModel()

# 4. Define Binary Cross-Entropy loss and optimizer
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 5. Training loop
epochs = 1000
for epoch in range(epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], BCE Loss: {loss.item():.4f}")

# 6. Evaluate model accuracy using a 0.5 probability threshold
with torch.no_grad():
    probabilities = model(X)
    predicted_classes = torch.ge(probabilities, 0.5).float()
    accuracy = (predicted_classes == y).float().mean()
    print(f"\nTraining Accuracy: {accuracy.item() * 100:.2f}%")

# 7. Inspect learned weights and bias
print("Learned Weights:", model.linear.weight.data)
print("Learned Bias:", model.linear.bias.data)
