"""
Vocabulary utilities for LaTeX tokenization.

Defines:
- Token to ID mapping
- ID to token mapping
- Special tokens
"""

from typing import List, Dict


# -------------------------
# Special tokens (must be fixed)
# -------------------------

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


class Vocab:
    """
    Vocabulary for LaTeX tokens.
    """

    def __init__(self, tokens: List[str]):
        """
        Args:
            tokens: List of LaTeX tokens (excluding special tokens)
        """
        # Full token list (special tokens first)
        self.tokens = SPECIAL_TOKENS + tokens

        # Token ↔ ID mappings
        self.token_to_id: Dict[str, int] = {
            token: idx for idx, token in enumerate(self.tokens)
        }
        self.id_to_token: Dict[int, str] = {
            idx: token for token, idx in self.token_to_id.items()
        }

        # Cache special token IDs
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.bos_id = self.token_to_id[BOS_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, tokens: List[str]) -> List[int]:
        """
        Convert a list of tokens into token IDs.

        Unknown tokens are mapped to <UNK>.
        """
        return [
            self.token_to_id.get(token, self.unk_id)
            for token in tokens
        ]

    def decode(self, ids: List[int]) -> List[str]:
        """
        Convert a list of token IDs back into tokens.
        """
        return [self.id_to_token[i] for i in ids]
