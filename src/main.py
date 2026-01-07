import torch
import numpy as np

from src.data.strokes import generate_dummy_strokes
from src.models.encoder import StrokeEncoder
from src.models.decoder import LatexDecoder
from src.data.vocab import Vocab
from src.config.token_list import LATEX_TOKENS


def main():
    print("Handwriting to LaTeX MVP scaffold")

    # -------------------------
    # Encoder sanity test
    # -------------------------
    B = 2
    T_enc = 200

    x_np = np.stack(
        [generate_dummy_strokes(T_enc) for _ in range(B)],
        axis=0
    )
    x = torch.from_numpy(x_np)

    encoder = StrokeEncoder(d_model=128)
    encoder_out = encoder(x)

    print("Input shape:", x.shape)
    print("Encoded shape:", encoder_out.shape)

    # -------------------------
    # Decoder sanity test
    # -------------------------
    vocab = Vocab(LATEX_TOKENS)

    decoder = LatexDecoder(
        vocab_size=len(vocab),
        d_model=128,
        pad_id=vocab.pad_id
    )

    T_dec = 16

    # Fake token batch: BOS followed by random tokens
    input_ids = torch.full(
        (B, T_dec),
        fill_value=vocab.bos_id,
        dtype=torch.long
    )

    input_ids[:, 1:] = torch.randint(
        low=0,
        high=len(vocab),
        size=(B, T_dec - 1)
    )

    logits = decoder(input_ids=input_ids, encoder_out=encoder_out)

    print("Decoder input_ids shape:", input_ids.shape)
    print("Decoder logits shape:", logits.shape)


if __name__ == "__main__":
    main()
