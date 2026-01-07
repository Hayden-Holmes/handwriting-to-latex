"""
Dataset for CROHME InkML training data with inline LaTeX truth.
"""

import os
import torch
from torch.utils.data import Dataset

from src.data.inkml_parser import parse_inkml
from src.data.strokes import normalize_strokes
from src.data.latex_tokenizer import tokenize_latex


class CROHMEDataset(Dataset):
    def __init__(
        self,
        inkml_dir,
        vocab,
        canvas_width=1000,
        canvas_height=1000,
        max_samples=None,
    ):
        self.inkml_paths = [
            os.path.join(inkml_dir, f)
            for f in os.listdir(inkml_dir)
            if f.endswith(".inkml")
        ]

        if max_samples is not None:
            self.inkml_paths = self.inkml_paths[:max_samples]

        self.vocab = vocab
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

    def __len__(self):
        return len(self.inkml_paths)

    def __getitem__(self, idx):
        path = self.inkml_paths[idx]

        parsed = parse_inkml(path)

        points = normalize_strokes(
            parsed,
            canvas_width=self.canvas_width,
            canvas_height=self.canvas_height,
        )
        points = points[:200]
        

        stroke_tensor = torch.from_numpy(points)

        if parsed["latex"] is None:
            raise ValueError(f"No LaTeX truth in {path}")

        tokens = tokens = tokenize_latex(parsed["latex"])
        token_ids = (
            [self.vocab.bos_id]
            + self.vocab.encode(tokens)
            + [self.vocab.eos_id]
        )

        token_tensor = torch.tensor(token_ids, dtype=torch.long)

        return stroke_tensor, token_tensor
