"""
Positional embedding 2D sin-cos.

Riscrittura in torch di util/pos_embed.py di facebookresearch/mae (CC BY-NC 4.0).
Rispetto all'originale:

- niente numpy: l'embedding si costruisce direttamente come tensore, cosi' si
  puo' registrare in un buffer senza passaggi intermedi;
- niente cls token: qui il MAE e' usato come autoencoder spaziale, ogni token
  deve corrispondere a una cella della griglia dei latenti (vedi models_mae.py).
"""

import torch


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: dimensione dell'output per posizione (deve essere pari)
    pos: tensore 1D di posizioni da codificare, (M,)
    return: (M, embed_dim)
    """
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim deve essere pari, ricevuto {embed_dim}")

    omega = torch.arange(embed_dim // 2, dtype=torch.float64)
    omega = omega / (embed_dim / 2.0)
    omega = 1.0 / (10000 ** omega)  # (D/2,)

    out = torch.einsum("m,d->md", pos.to(torch.float64), omega)  # (M, D/2)

    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # (M, D)


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """
    Embedding sin-cos per una griglia grid_size x grid_size: meta' dei canali
    codificano la riga, meta' la colonna.

    L'ordine dei token e' quello di PatchEmbed con flatten=True, cioe'
    row-major (h che scorre lento, w veloce).

    return: (grid_size * grid_size, embed_dim)
    """
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim deve essere pari, ricevuto {embed_dim}")

    coords = torch.arange(grid_size, dtype=torch.float64)
    grid_h, grid_w = torch.meshgrid(coords, coords, indexing="ij")

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid_h.reshape(-1))
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid_w.reshape(-1))

    return torch.cat([emb_h, emb_w], dim=1).float()  # (H*W, D)
