import torch
import torch.nn as nn


class LatexDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        pad_id: int = 0,
        max_len: int = 512,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.d_model = d_model

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id,
        )

        self.pos_embedding = nn.Embedding(max_len, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
        )

        self.output_proj = nn.Linear(d_model, vocab_size)

    def generate_square_subsequent_mask(self, sz: int):
        """
        Causal mask for decoder self-attention.
        """
        return torch.triu(
            torch.ones(sz, sz, device=self.embedding.weight.device),
            diagonal=1,
        ).bool()

    def forward(
        self,
        input_ids: torch.Tensor,              # (B, T_dec)
        encoder_out: torch.Tensor,             # (B, T_enc, D)
        tgt_key_padding_mask: torch.Tensor = None,     # (B, T_dec)
        memory_key_padding_mask: torch.Tensor = None,  # (B, T_enc)
    ):
        B, T = input_ids.shape

        # token embeddings
        x = self.embedding(input_ids)  # (B, T, D)

        # positional embeddings
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = x + self.pos_embedding(positions)

        # causal mask
        tgt_mask = self.generate_square_subsequent_mask(T)

        # transformer expects (T, B, D)
        x = x.transpose(0, 1)
        memory = encoder_out.transpose(0, 1)

        out = self.transformer_decoder(
            x,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        out = out.transpose(0, 1)  # (B, T, D)
        logits = self.output_proj(out)  # (B, T, vocab)

        return logits
