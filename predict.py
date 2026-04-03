"""Predict digit from image."""
import sys, torch
from PIL import Image
from torchvision import transforms
from models.cnn import MNISTNet

def predict(path):
    model = MNISTNet()
    model.load_state_dict(torch.load("models/mnist_cnn.pth", map_location="cpu"))
    model.eval()
    img = transforms.Compose([transforms.Grayscale(), transforms.Resize((28,28)), transforms.ToTensor(), transforms.Normalize((0.1307,),(0.3081,))])(Image.open(path)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(img), 1)[0]
    pred = probs.argmax().item()
    print(f"Predicted: {pred} ({probs[pred]:.1%})")

if __name__ == "__main__":
    predict(sys.argv[1]) if len(sys.argv) > 1 else print("Usage: python predict.py <image>")
