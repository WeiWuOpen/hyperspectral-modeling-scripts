import torch
import torch.nn as nn

class CNNClassifier(nn.Module):
    def __init__(self, input_size, num_classes, conv_channels=[32, 64, 128],
                 fc_units=[128, 64], kernel_sizes=[3, 3, 3], dropout_rate=0.2, leaky_relu_alpha=0.1):
        super(CNNClassifier, self).__init__()
        layers = []
        in_channels = 1

        for i, out_channels in enumerate(conv_channels):
            kernel_size = kernel_sizes[i] if i < len(kernel_sizes) else 3
            layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2))
            layers.append(nn.BatchNorm1d(out_channels))
            layers.append(nn.LeakyReLU(leaky_relu_alpha))
            layers.append(nn.MaxPool1d(2))
            layers.append(nn.Dropout(dropout_rate))
            in_channels = out_channels
        self.conv = nn.Sequential(*layers)

        conv_output_size = input_size
        for _ in conv_channels:
            conv_output_size = conv_output_size // 2

        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size * in_channels, fc_units[0]),
            nn.LeakyReLU(leaky_relu_alpha),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_units[0], fc_units[1]),
            nn.LeakyReLU(leaky_relu_alpha),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_units[1], num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x
