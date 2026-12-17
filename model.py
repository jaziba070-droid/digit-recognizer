import torch
from torch import nn

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Finds shapes in the image: lines, curves, loops
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 14x14 -> 7x7
        )

        # Decides which digit it is
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),   # 10 scores, for digits 0 to 9
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# A quick test with one fake image
if __name__ == "__main__":
    model = DigitCNN()
    fake_image = torch.randn(1, 1, 28, 28)
    print(model)
    print("Output shape:", model(fake_image).shape)