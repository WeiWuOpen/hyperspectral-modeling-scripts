import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, num_classes, hidden_size=64, num_layers=1,
                 fc_units=[128, 64], dropout_rate=0.2, leaky_relu_alpha=0.1):
        super(LSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(hidden_size * 2, fc_units[0]),
            nn.LeakyReLU(leaky_relu_alpha),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_units[0], fc_units[1]),
            nn.LeakyReLU(leaky_relu_alpha),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_units[1], num_classes)
        )

    def forward(self, x):

        x = x.unsqueeze(-1)
        h_lstm, _ = self.lstm(x)

        h_lstm = h_lstm[:, -1, :]
        x = self.fc_layers(h_lstm)
        return x
