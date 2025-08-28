import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # image starts as 28x28
        # then it stays at 28x28 (from size 3 kernel plus padding = 1)
        # then 24x24 (from maxpooling)
        # then 14x14 again (another size 3 kernel plus padding = 1)
        # finally 7x7 from maxpooling again
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1) # 1 input channel (Greyscale), 6 output channels (32 feature maps), 3x3 kernel
        self.pool = nn.MaxPool2d(2, 2) # compact feature maps with 2x2 kernel and slide of 2, shrinks it by factor of 2
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1) # 32 input feature maps, 64 output feature maps, 3x3 kernel
        self.fc1 = nn.Linear(64*7*7, 128) # 64 7x7 feature maps, all flattened to a 3136 dimensional vector to be passed through the linear layers
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # preserve the batch dimension
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train(model, epochs, trainloader, optimizer, loss_function):
    model.train()
    for i in range(epochs):
        running_loss = 0
        count = 0
        for j, data in enumerate(trainloader):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() # returns just an int of loss
            count+=1
        print(f'Epoch {i + 1}, loss: {running_loss / count:.3f}')
        test(model, test_loader)

def test(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
      for images, labels in test_loader:
          images = images.to(device)
          labels = labels.to(device)
          outputs = model(images)
          predicted = torch.argmax(outputs, dim=1)
          correct+= (predicted == labels).sum().item()
          total += labels.size(0)
    print(f"Accuracy: {correct/total*100:.2f}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_set = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, 64, shuffle=True)
test_loader = DataLoader(test_set, 64, shuffle=False)

model = CNN().to(device)

learning_rate = 0.001
epochs = 10

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), learning_rate)

train(model, epochs, train_loader, optimizer, criterion)