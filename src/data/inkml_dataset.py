"""
Dataset for real InkML stroke data + LaTeX labels.
"""

import os
import torch
from torch.utils.data import Dataset

from src.data.inkml_parser import parse_inkml
from src.data.strokes import normalize_strokes


class InkMLDataset(Dataset):
    def __init__(
        self,
        inkml_paths,
        token_sequences,
        vocab,
        canvas_width=1000,
        canvas_height=1000,
    ):
        """
        Args:
            inkml_paths: list of paths to .inkml files
            token_sequences: list of token lists (strings)
            vocab: Vocab instance
        """
        assert len(inkml_paths) == len(token_sequences)

        self.inkml_paths = inkml_paths
        self.token_sequences = token_sequences
        self.vocab = vocab
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

    def __len__(self):
        return len(self.inkml_paths)

    def __getitem__(self, idx):
        inkml_path = self.inkml_paths[idx]
        tokens = self.token_sequences[idx]

        raw = parse_inkml(inkml_path)
        points = normalize_strokes(
            raw,
            canvas_width=self.canvas_width,
            canvas_height=self.canvas_height,
        )

        stroke_tensor = torch.from_numpy(points)

        token_ids = (
            [self.vocab.bos_id]
            + self.vocab.encode(tokens)
            + [self.vocab.eos_id]
        )

        token_tensor = torch.tensor(token_ids, dtype=torch.long)

        return stroke_tensor, token_tensor
