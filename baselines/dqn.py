from torch import nn


class DQN(nn.Module):
    def __init__(self, input_channels=3, num_actions=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((10, 10)),
            nn.Flatten(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64 * 10 * 10, 512), nn.ReLU(), nn.Linear(512, num_actions)
        )

    def forward(self, x):
        x = x.float() / 255.0
        x = self.features(x)
        return self.classifier(x)
