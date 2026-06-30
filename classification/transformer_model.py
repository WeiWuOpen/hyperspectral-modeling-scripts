import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.position_embeddings = nn.Embedding(max_len, d_model)
        self.position_ids = torch.arange(max_len, dtype=torch.long).unsqueeze(0)

    def forward(self, x):
        positions = self.position_embeddings(self.position_ids[:, :x.size(1)].to(x.device))
        x = x + positions
        return self.dropout(x)

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, d_model=256, nhead=4,
                 num_layers=4, dim_feedforward=512, dropout=0.1, activation='relu'):
        super(TransformerClassifier, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            activation=activation, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, src):
        if src.dim() == 2:
            src = src.unsqueeze(1)
        src = self.embedding(src)
        src = self.norm(src)
        src = self.pos_encoder(src)
        transformer_output = self.transformer_encoder(src)
        output = self.fc(self.dropout(transformer_output.mean(dim=1)))
        return output
