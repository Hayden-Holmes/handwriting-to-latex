"""
Training loop for Handwriting-to-LaTeX
with padding masks and AMP timing diagnostics.
"""

import time
import torch
from torch.utils.data import DataLoader

from src.data.dataset import collate_fn
from src.data.vocab import Vocab
from src.data.crohme_dataset import CROHMEDataset
from src.models.encoder import StrokeEncoder
from src.models.decoder import LatexDecoder
from src.config.token_list import LATEX_TOKENS


def decode_to_tokens(ids, vocab: Vocab):
    tokens = []
    for i in ids:
        if i == vocab.eos_id:
            break
        if i not in (vocab.bos_id, vocab.pad_id):
            tokens.append(vocab.id_to_token[int(i)])
    return tokens


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("torch version:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("cuda device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("cuda name:", torch.cuda.get_device_name(0))


    vocab = Vocab(LATEX_TOKENS)

    dataset = CROHMEDataset(
        inkml_dir="data/CROHME2011/training",
        vocab=vocab,
        max_samples=None,
    )

    # DataLoader settings:
    # - If you set num_workers > 0, you can set persistent_workers=True
    # - If num_workers == 0, persistent_workers MUST be False
    num_workers = 0
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id=vocab.pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    encoder = StrokeEncoder(
        d_model=128,
        num_layers=2,
    ).to(device)

    decoder = LatexDecoder(
        vocab_size=len(vocab),
        d_model=128,
        pad_id=vocab.pad_id,
    ).to(device)

    print("Encoder device:", next(encoder.parameters()).device)
    print("Decoder device:", next(decoder.parameters()).device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=5e-4,
    )

    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_id)

    # Mixed precision (CUDA only)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    num_epochs = 20

    for epoch in range(1, num_epochs + 1):
        encoder.train()
        decoder.train()

        total_loss = 0.0
        t_epoch0 = time.perf_counter()
        t_data = 0.0
        t_step = 0.0
        prev_end = time.perf_counter()
        

        for batch in loader:
            # measure data loading time
            t0 = time.perf_counter()
            t_data += (t0 - prev_end)   # time spent waiting for DataLoader
         

            (
                encoder_inputs,
                decoder_inputs,
                decoder_targets,
                encoder_pad_mask,
                decoder_pad_mask,
            ) = batch

            t1 = time.perf_counter()
            t_data += (t1 - t0)

            # measure training step
            t2 = time.perf_counter()

            encoder_inputs = encoder_inputs.to(device, non_blocking=True)
            decoder_inputs = decoder_inputs.to(device, non_blocking=True)
            decoder_targets = decoder_targets.to(device, non_blocking=True)
            encoder_pad_mask = encoder_pad_mask.to(device, non_blocking=True)
            decoder_pad_mask = decoder_pad_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda',enabled=use_amp):
                encoder_out = encoder(
                    encoder_inputs,
                    src_key_padding_mask=encoder_pad_mask,
                )

                logits = decoder(
                    decoder_inputs,
                    encoder_out,
                    tgt_key_padding_mask=decoder_pad_mask,
                    memory_key_padding_mask=encoder_pad_mask,
                )

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    decoder_targets.reshape(-1),
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            t3 = time.perf_counter()
            t_step += (t3 - t2)
            prev_end = t3

        avg_loss = total_loss / len(loader)
        t_epoch1 = time.perf_counter()

        print(
            f"Epoch {epoch} | Loss: {avg_loss:.4f} | "
            f"epoch={t_epoch1 - t_epoch0:.1f}s data={t_data:.1f}s step={t_step:.1f}s"
        )

        # Optional: keep your old periodic loss log (now redundant with the timing print)
        if epoch % 25 == 0 or epoch == 1:
            print(f"[log] Epoch {epoch} | Loss: {avg_loss:.4f}")

    print("Training complete.")


if __name__ == "__main__":
    train()
