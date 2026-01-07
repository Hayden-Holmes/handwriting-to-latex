import torch
import torch.nn as nn


class StrokeEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)

        self.pos_embedding = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

    def forward(
        self,
        x: torch.Tensor,                 # (B, T, 4)
        src_key_padding_mask: torch.Tensor = None,  # (B, T)
    ):
        B, T, _ = x.shape

        x = self.input_proj(x)  # (B, T, D)

        positions = torch.arange(T, device=x.device).unsqueeze(0)
        x = x + self.pos_embedding(positions)

        x = self.transformer_encoder(
            x.transpose(0, 1),
            src_key_padding_mask=src_key_padding_mask,
        )

        return x.transpose(0, 1)  # (B, T, D)
