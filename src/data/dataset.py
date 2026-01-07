"""
Dataset utilities for Handwriting-to-LaTeX MVP.

Each sample consists of:
- stroke_points: Tensor of shape (T_enc, 4)
- token_ids:     Tensor of shape (T_dec)

This dataset is intentionally minimal and supports:
- variable-length stroke sequences
- variable-length token sequences
- padding handled in a custom collate function
"""

from typing import List, Tuple
import torch
from torch.utils.data import Dataset


class HandwritingLatexDataset(Dataset):
    """
    Simple dataset for (strokes, LaTeX tokens) pairs.
    """

    def __init__(
        self,
        stroke_sequences: List[torch.Tensor],
        token_sequences: List[torch.Tensor],
    ):
        """
        Args:
            stroke_sequences: list of Tensors, each (T_enc, 4)
            token_sequences:  list of Tensors, each (T_dec)
        """
        assert len(stroke_sequences) == len(token_sequences)

        self.stroke_sequences = stroke_sequences
        self.token_sequences = token_sequences

    def __len__(self) -> int:
        return len(self.stroke_sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.stroke_sequences[idx], self.token_sequences[idx]


import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch, pad_id: int):
    strokes, token_seqs = zip(*batch)

    # strokes: list of (Ti, 4)
    stroke_lens = [s.size(0) for s in strokes]
    strokes_padded = pad_sequence(strokes, batch_first=True)

    # encoder padding mask: True = PAD
    encoder_pad_mask = torch.zeros(
        strokes_padded.size(0),
        strokes_padded.size(1),
        dtype=torch.bool,
    )
    for i, l in enumerate(stroke_lens):
        encoder_pad_mask[i, l:] = True

    # tokens
    token_lens = [t.size(0) for t in token_seqs]
    tokens_padded = pad_sequence(
        token_seqs, batch_first=True, padding_value=pad_id
    )

    decoder_inputs = tokens_padded[:, :-1]
    decoder_targets = tokens_padded[:, 1:]

    decoder_pad_mask = decoder_inputs.eq(pad_id)

    return (
        strokes_padded,
        decoder_inputs,
        decoder_targets,
        encoder_pad_mask,
        decoder_pad_mask,
    )
