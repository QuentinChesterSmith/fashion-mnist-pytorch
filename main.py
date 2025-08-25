import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # image starts as 28x28
        # then it goes to 24x24 (from size 5 kernel)
        # then 12x12 (from maxpooling)
        # then 8x8 (another size 5 kernel)
        # finally 4x4 from maxpooling again
        self.conv1 = nn.Conv2d(1, 6, 5) # 1 input channel (Greyscale), 6 output channels (6 feature maps), 5x5 kernel
        self.pool = nn.MaxPool2d(2, 2) # compact feature maps with 2x2 kernel and slide of 2, shrinks it by factor of 2
        self.conv2 = nn.Conv2d(6, 16, 5) # 6 input feature maps, 16 output feature maps, 5x5 kernel
        self.fc1 = nn.Linear(16*4*4, 120) # 16 4x4 feature maps, all flattened to a 256 dimensional vector to be passed through the linear layers
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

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

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            # print stats
            running_loss += loss.item() # returns just an int of loss
            count+=1
        print(f'Epoch {i + 1}, loss: {running_loss / count:.3f}')
        running_loss = 0.0

def test(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    for images, labels in test_loader:
        outputs = model(images)
        predicted = torch.argmax(outputs, 1)
        correct+= (predicted == outputs).sum().item()
        total +=1
    print(f"Accuracy: {correct/total:.2f}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_set = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, 64, shuffle=True)
test_loader = DataLoader(test_set, 64, shuffle=False)

model = CNN()

learning_rate = 0.001
epochs = 10

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), learning_rate, momentum=0.9)

train(model, epochs, train_loader, optimizer, criterion)
test(model, test_loader)