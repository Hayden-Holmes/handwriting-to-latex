from src.data.crohme_dataset import CROHMEDataset
from src.data.vocab import Vocab
from src.config.token_list import LATEX_TOKENS

vocab = Vocab(LATEX_TOKENS)

dataset = CROHMEDataset(
    inkml_dir="data/CROHME2011/training",
    vocab=vocab,
    max_samples=1,
)

strokes, tokens = dataset[0]
print(strokes.shape)
print(tokens)
from src.data.vocab import Vocab
from src.config.token_list import LATEX_TOKENS

vocab = Vocab(LATEX_TOKENS)

decoded = vocab.decode(tokens.tolist())
print(decoded)

