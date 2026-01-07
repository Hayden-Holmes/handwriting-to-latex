"""
Greedy decoding utilities for Handwriting-to-LaTeX MVP.
"""

import torch


@torch.no_grad()
def greedy_decode(
    encoder,
    decoder,
    encoder_inputs: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_len: int = 64,
):
    """
    Greedy autoregressive decoding.

    Args:
        encoder: StrokeEncoder
        decoder: LatexDecoder
        encoder_inputs: (B, T_enc, 4)
        bos_id: <BOS> token id
        eos_id: <EOS> token id
        max_len: maximum number of tokens to generate

    Returns:
        output_ids: Tensor of shape (B, T_out)
    """
    device = encoder_inputs.device
    batch_size = encoder_inputs.size(0)

    # Encode strokes once
    encoder_out = encoder(encoder_inputs)

    # Initialize with BOS
    output_ids = torch.full(
        (batch_size, 1),
        fill_value=bos_id,
        dtype=torch.long,
        device=device,
    )

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        logits = decoder(
            input_ids=output_ids,
            encoder_out=encoder_out,
        )

        # Take last timestep
        next_token_logits = logits[:, -1, :]
        next_tokens = torch.argmax(next_token_logits, dim=-1)

        output_ids = torch.cat(
            [output_ids, next_tokens.unsqueeze(1)], dim=1
        )

        finished |= (next_tokens == eos_id)
        if finished.all():
            break

    return output_ids
import torch
import torch.nn.functional as F


def beam_search_decode(
    encoder,
    decoder,
    encoder_inputs,
    bos_id: int,
    eos_id: int,
    beam_size: int = 5,
    max_len: int = 64,
):
    device = encoder_inputs.device

    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        encoder_out = encoder(encoder_inputs)

        # Each beam: (token_ids, log_prob)
        beams = [
            (torch.tensor([bos_id], device=device), 0.0)
        ]

        for _ in range(max_len):
            new_beams = []

            for seq, score in beams:
                if seq[-1].item() == eos_id:
                    new_beams.append((seq, score))
                    continue

                logits = decoder(
                    seq.unsqueeze(0),
                    encoder_out,
                )[:, -1, :]

                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

                topk = torch.topk(log_probs, beam_size)

                for i in range(beam_size):
                    next_tok = topk.indices[i]
                    next_score = score + topk.values[i].item()
                    new_seq = torch.cat([seq, next_tok.view(1)])
                    new_beams.append((new_seq, next_score))

            # Keep top beams
            beams = sorted(
                new_beams, key=lambda x: x[1], reverse=True
            )[:beam_size]

        # Return best sequence
        best_seq, _ = beams[0]
        return best_seq.unsqueeze(0)
