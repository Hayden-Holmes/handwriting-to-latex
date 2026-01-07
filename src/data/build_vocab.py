import os

from src.data.inkml_parser import parse_inkml
from src.data.latex_tokenizer import tokenize_latex


def build_symbol_vocab(inkml_dir: str):
    vocab = set()

    for fname in os.listdir(inkml_dir):
        if not fname.endswith(".inkml"):
            continue

        path = os.path.join(inkml_dir, fname)
        parsed = parse_inkml(path)

        latex = parsed.get("latex")
        if latex is None:
            continue

        tokens = tokenize_latex(latex)
        for tok in tokens:
            vocab.add(tok)

    return sorted(vocab)


if __name__ == "__main__":
    inkml_dir = "data/CROHME2011/training"
    vocab = build_symbol_vocab(inkml_dir)

    for tok in vocab:
        print(tok)
