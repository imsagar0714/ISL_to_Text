import torch
from torch import nn


class CNNLSTMClassifier(nn.Module):
    def __init__(self, num_classes: int, grid_size: int = 14) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        conv_output_size = 256
        self.lstm = nn.LSTM(
            input_size=conv_output_size,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, channels, height, width = x.shape
        x = x.reshape(batch_size * time_steps, channels, height, width)
        x = self.cnn(x)
        x = x.flatten(start_dim=1)
        # Each frame becomes a learned embedding before the LSTM models gesture motion.
        x = x.reshape(batch_size, time_steps, -1)
        output, _ = self.lstm(x)
        output = self.dropout(output[:, -1, :])
        return self.classifier(output)
