"""Train CNN on MNIST."""
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.cnn import MNISTNet

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_data = datasets.MNIST("data", train=True, download=True, transform=transform)
    test_data = datasets.MNIST("data", train=False, transform=transform)
    model = MNISTNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(10):
        model.train()
        for bx, by in DataLoader(train_data, batch_size=64, shuffle=True):
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            criterion(model(bx), by).backward()
            optimizer.step()
        model.eval()
        correct = sum((model(bx.to(device)).argmax(1) == by.to(device)).sum().item() for bx, by in DataLoader(test_data, batch_size=1000))
        print(f"Epoch {epoch+1}/10 — Accuracy: {correct/len(test_data):.4f}")
    torch.save(model.state_dict(), "models/mnist_cnn.pth")

if __name__ == "__main__":
    train()
