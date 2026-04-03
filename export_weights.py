"""Export model weights to JSON for browser inference."""
import json, torch
from models.cnn import MNISTNet

def export():
    model = MNISTNet()
    model.load_state_dict(torch.load("models/mnist_cnn.pth", map_location="cpu"))
    weights = {k: v.numpy().tolist() for k, v in model.state_dict().items()}
    with open("models/weights.json", "w") as f:
        json.dump(weights, f)
    print(f"Exported to models/weights.json")

if __name__ == "__main__":
    export()
