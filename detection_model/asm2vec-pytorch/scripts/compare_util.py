import torch
import torch.nn as nn
import click
import asm2vec
import os
from loguru import logger

DEFAULT_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model_best.pt"))


def cosine_similarity(v1, v2):
    return (v1 @ v2 / (v1.norm() * v2.norm())).item()


def compare_functions(ipath1, ipath2, mpath = None, epochs = 30, device = 'cuda', lr = 0.02, return_vectors = False):
    """
    
    
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if mpath is None:
        mpath = DEFAULT_MODEL_PATH
    
    # load model, tokens
    # print(f"[*] loading model from {mpath}")
    # print(f"[*] loading data from {ipath1}")
    # print(f"[*] loading data from {ipath2}")
    model, tokens = asm2vec.utils.load_model(mpath, device=device)
    functions, tokens_new = asm2vec.utils.load_data([ipath1, ipath2])
    tokens.update(tokens_new)
    model.update(2, tokens.size())
    model = model.to(device)
    
    # train function embedding
    model = asm2vec.utils.train(
        functions,
        tokens,
        model=model,
        epochs=epochs,
        device=device,
        mode='test',
        learning_rate=lr
    )

    # compare 2 function vectors
    indices = torch.tensor([0, 1], device=device)
    v1, v2 = model.embeddings_f(indices)

    logger.success(f'cosine similarity : {cosine_similarity(v1, v2):.6f}')
    if return_vectors:
        return cosine_similarity(v1, v2), v1, v2
    else:
        return cosine_similarity(v1, v2)

if __name__ == '__main__':
    compare_functions(
        ipath1="./detection_model/asm2vec-pytorch/asm/1b9e342e7105d7fef3db04e77f2fd90402bccde093b6b23d64b439d15f1f2dcc",
        ipath2='./detection_model/asm2vec-pytorch/asm/1b9e342e7105d7fef3db04e77f2fd90402bccde093b6b23d64b439d15f1f2dcc')
