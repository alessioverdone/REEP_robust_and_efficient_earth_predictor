"""
Masked Autoencoder (MAE) - dataset Sentinel-2 .

Derivato da models_mae.py di facebookresearch/mae (licenza CC BY-NC 4.0: uso
accademico, va citato). L'originale non gira cosi' com'e' con timm 1.x: usa
Block(..., qk_scale=None), argomento rimosso dopo timm 0.4. Qui la struttura e'
la stessa, ma con quattro differenze che servono
a renderlo un sostituto dell'AutoencoderKL come first stage della diffusione:

1. in_chans e img_size parametrici: 4 bande Sentinel-2 a 128x128, non 3 a 224.

2. Niente cls token. Il MAE originale lo tiene per il transfer a classificazione,
   qui non serve e romperebbe la corrispondenza 1:1 fra token e celle della
   griglia latente.

3. Collo di bottiglia sui latenti. L'encoder produce token di dimensione
   embed_dim, ma il DiT vuole una mappa (latent_channels, H/p, W/p) con
   latent_channels piccolo (4, come i canali del VAE). Una proiezione lineare
   embed_dim -> latent_channels chiude l'encoder e una latent_channels ->
   decoder_embed_dim apre il decoder (al posto di decoder_embed dell'originale).
   Con patch_size=4 su immagini 128 la griglia e' 32x32: esattamente la stessa
   forma dei latenti del VAE, quindi il DiT non va toccato.

4. API encode/decode sull'intera griglia (encode_to_grid / decode_from_grid),
   senza mascheramento: e' quella che usa la diffusione a valle. Il percorso
   mascherato (forward) resta quello del MAE e si usa solo in pretraining.

Il mascheramento e' identico all'originale: shuffle per campione via argsort di
rumore uniforme, si tengono i primi len_keep token, mask 0=visibile 1=mascherato.
"""

from functools import partial

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint_utils
from timm.models.vision_transformer import Block, PatchEmbed

from .pos_embed import get_2d_sincos_pos_embed


class MaskedAutoencoderViT(nn.Module):
    """
    MAE con backbone ViT e collo di bottiglia sui latenti.

    latent_channels=None disattiva il collo di bottiglia: i latenti restano a
    embed_dim canali. Serve solo se si vuole un MAE "puro" per studiare le
    rappresentazioni; per la diffusione tenere il valore basso (4 = drop-in del
    VAE attuale).
    """

    def __init__(
        self,
        img_size=128,
        patch_size=4,
        in_chans=4,
        embed_dim=512,
        depth=8,
        num_heads=8,
        decoder_embed_dim=256,
        decoder_depth=4,
        decoder_num_heads=8,
        mlp_ratio=4.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        norm_pix_loss=False,
        latent_channels=4,
        use_checkpoint=False,
    ):
        super().__init__()

        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size={img_size} non e' divisibile per patch_size={patch_size}"
            )

        self.img_size = img_size
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.embed_dim = embed_dim
        self.latent_channels = latent_channels if latent_channels else embed_dim
        self.norm_pix_loss = norm_pix_loss
        self.use_checkpoint = use_checkpoint

        # Iperparametri risolti, salvati dentro il checkpoint da train_mae.py e
        # riletti da first_stage.py. Devono esserci tutti, anche quelli che non
        # cambiano la forma dei pesi: num_heads e mlp_ratio non si vedono dallo
        # state_dict (qkv e' sempre dim -> 3*dim), quindi ricostruire il modello
        # con un valore diverso passerebbe load_state_dict e darebbe risultati
        # sbagliati in silenzio. use_checkpoint no: e' solo runtime.
        self.config = dict(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            decoder_embed_dim=decoder_embed_dim,
            decoder_depth=decoder_depth,
            decoder_num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            norm_pix_loss=norm_pix_loss,
            latent_channels=self.latent_channels,
        )

        # --- encoder ---------------------------------------------------------
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # sin-cos fisso, non addestrato: registrato come buffer cosi' finisce
        # nello state_dict e segue il modello su device/dtype.
        self.register_buffer(
            "pos_embed", torch.zeros(1, num_patches, embed_dim), persistent=True
        )

        self.blocks = nn.ModuleList(
            [
                Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        # collo di bottiglia: embed_dim -> latent_channels
        self.to_latent = (
            nn.Linear(embed_dim, latent_channels, bias=True)
            if latent_channels
            else nn.Identity()
        )

        # --- decoder ---------------------------------------------------------
        # prende il posto di decoder_embed dell'originale: parte dai latenti,
        # non dai token a embed_dim.
        self.from_latent = nn.Linear(self.latent_channels, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.register_buffer(
            "decoder_pos_embed",
            torch.zeros(1, num_patches, decoder_embed_dim),
            persistent=True,
        )

        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    decoder_embed_dim,
                    decoder_num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim, patch_size ** 2 * in_chans, bias=True
        )

        self.initialize_weights()

    # ------------------------------------------------------------------ init
    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], self.grid_size)
        self.pos_embed.data.copy_(pos_embed.unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1], self.grid_size
        )
        self.decoder_pos_embed.data.copy_(decoder_pos_embed.unsqueeze(0))

        # patch_embed inizializzato come un Linear, non come una Conv2d
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        torch.nn.init.normal_(self.mask_token, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # -------------------------------------------------------------- patching
    def patchify(self, imgs):
        """
        imgs: (N, C, H, W) -> (N, L, p*p*C), stesso ordine row-major dei token.
        """
        p = self.patch_size
        c = self.in_chans
        if imgs.shape[2] != imgs.shape[3] or imgs.shape[2] % p != 0:
            raise ValueError(
                f"immagini {tuple(imgs.shape[-2:])} non compatibili con patch_size={p}"
            )

        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], c, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p ** 2 * c)

    def unpatchify(self, x):
        """
        (N, L, p*p*C) -> (N, C, H, W)
        """
        p = self.patch_size
        c = self.in_chans
        h = w = self.grid_size
        if x.shape[1] != h * w:
            raise ValueError(f"attesi {h * w} token, ricevuti {x.shape[1]}")

        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    # -------------------------------------------------------------- masking
    def random_masking(self, x, mask_ratio):
        """
        Mascheramento casuale per campione, via shuffle (identico all'originale).

        x: [N, L, D]
        return: token visibili [N, len_keep, D], mask [N, L] (0 tieni, 1 togli),
                ids_restore [N, L] per rimettere i token nell'ordine originale.
        """
        N, L, D = x.shape
        len_keep = max(1, int(L * (1 - mask_ratio)))

        noise = torch.rand(N, L, device=x.device)

        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    # -------------------------------------------------------------- forward
    def _run_blocks(self, x, blocks):
        for blk in blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint_utils.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward_encoder(self, imgs, mask_ratio):
        """
        return: latenti dei soli token visibili [N, len_keep, latent_channels],
                mask, ids_restore
        """
        x = self.patch_embed(imgs)
        x = x + self.pos_embed

        x, mask, ids_restore = self.random_masking(x, mask_ratio)

        x = self._run_blocks(x, self.blocks)
        x = self.norm(x)
        z = self.to_latent(x)

        return z, mask, ids_restore

    def forward_decoder(self, z, ids_restore):
        """
        z: latenti dei token visibili [N, len_keep, latent_channels]
        return: pixel predetti per ogni patch [N, L, p*p*C]
        """
        x = self.from_latent(z)

        L = ids_restore.shape[1]
        n_masked = L - x.shape[1]
        if n_masked > 0:
            mask_tokens = self.mask_token.repeat(x.shape[0], n_masked, 1)
            x = torch.cat([x, mask_tokens], dim=1)

        # Il gather va fatto sempre, anche con mask_ratio=0: i token visibili
        # escono da random_masking in ordine mescolato.
        x = torch.gather(
            x, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2])
        )

        x = x + self.decoder_pos_embed
        x = self._run_blocks(x, self.decoder_blocks)
        x = self.decoder_norm(x)

        return self.decoder_pred(x)

    def forward_loss(self, imgs, pred, mask, loss_on_all_patches=False, valid=None):
        """
        MSE per patch. Di default mediata sulle sole patch mascherate (obiettivo
        MAE); con loss_on_all_patches su tutte, che e' quello che serve quando il
        modello va usato come autoencoder (fase di finetune).

        valid: None = ogni pixel conta. Altrimenti (N, 1, H, W) a 1 sui pixel da usare
        (autoencoder.loss_pixels=valid, quelli senza nuvole): l'errore quadratico e'
        mediato sui soli pixel validi delle patch scelte (le mascherate, o tutte), tutte
        le bande. Senza pixel nuvolosi e' lo stesso numero di valid=None, perche' ogni
        patch ha lo stesso numero di pixel.
        """
        target = self.patchify(imgs)

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5

        squared = (pred - target) ** 2  # [N, L, p*p*C]
        n_masked = mask.sum()
        all_patches = loss_on_all_patches or n_masked == 0

        if valid is None:
            loss = squared.mean(dim=-1)  # [N, L]
            if all_patches:
                return loss.mean()
            return (loss * mask).sum() / n_masked

        # the weights of every value of every patch, in the order of `squared`
        weights = self.patchify(valid.to(dtype=squared.dtype).expand(-1, self.in_chans, -1, -1))
        error = (squared * weights).sum(dim=-1)      # [N, L], valid pixels only
        count = weights.sum(dim=-1)                  # [N, L], how many of them
        if not all_patches:
            error, count = error * mask, count * mask
        return error.sum() / count.sum().clamp_min(1.0)

    def forward(self, imgs, mask_ratio=0.75, loss_on_all_patches=False, valid=None):
        """
        Percorso di training MAE.

        valid: see forward_loss.
        return: loss, pred [N, L, p*p*C], mask [N, L]
        """
        z, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(z, ids_restore)
        loss = self.forward_loss(imgs, pred, mask, loss_on_all_patches, valid)
        return loss, pred, mask

    # ------------------------------------------------- API da first stage
    def encode_to_grid(self, imgs):
        """
        Encode senza mascheramento, come lo usa la diffusione.

        imgs: (N, C, img_size, img_size)
        return: (N, latent_channels, grid_size, grid_size)
        """
        x = self.patch_embed(imgs)
        x = x + self.pos_embed
        x = self._run_blocks(x, self.blocks)
        x = self.norm(x)
        z = self.to_latent(x)  # [N, L, c]

        n, _, c = z.shape
        z = z.transpose(1, 2).reshape(n, c, self.grid_size, self.grid_size)
        return z.contiguous()

    def decode_from_grid(self, z):
        """
        Decode da una griglia latente completa, senza mask token.

        z: (N, latent_channels, grid_size, grid_size)
        return: (N, C, img_size, img_size)
        """
        if z.shape[-2:] != (self.grid_size, self.grid_size):
            raise ValueError(
                f"latenti {tuple(z.shape[-2:])}, attesi "
                f"({self.grid_size}, {self.grid_size})"
            )

        n, c = z.shape[0], z.shape[1]
        tokens = z.reshape(n, c, self.grid_size * self.grid_size).transpose(1, 2)

        x = self.from_latent(tokens)
        x = x + self.decoder_pos_embed
        x = self._run_blocks(x, self.decoder_blocks)
        x = self.decoder_norm(x)
        pred = self.decoder_pred(x)

        return self.unpatchify(pred)

    def reconstruct(self, imgs):
        """Ricostruzione completa, senza mascheramento. Utile per le metriche."""
        return self.decode_from_grid(self.encode_to_grid(imgs))


# ---------------------------------------------------------------------------
# Preset. Il primo e' quello pensato come sostituto del VAE attuale:
# patch 4 su 128 -> griglia 32x32, 4 canali latenti, stessa forma dei latenti
# che il DiT sta gia' usando (input_size 32, vae_down_ratio 4, in_channels 4).
# ---------------------------------------------------------------------------
def mae_s2_p4(**kwargs):
    cfg = dict(
        img_size=128,
        patch_size=4,
        in_chans=4,
        embed_dim=512,
        depth=8,
        num_heads=8,
        decoder_embed_dim=256,
        decoder_depth=4,
        decoder_num_heads=8,
        latent_channels=4,
    )
    cfg.update(kwargs)
    return MaskedAutoencoderViT(**cfg)


def mae_s2_p8(**kwargs):
    """
    Variante piu' leggera: patch 8 -> griglia 16x16 (256 token invece di 1024).
    Comprime 8x invece di 4x, quindi richiede di aggiornare il config del DiT
    (input_size: 16, vae_down_ratio: 8).
    """
    cfg = dict(
        img_size=128,
        patch_size=8,
        in_chans=4,
        embed_dim=512,
        depth=8,
        num_heads=8,
        decoder_embed_dim=256,
        decoder_depth=4,
        decoder_num_heads=8,
        latent_channels=4,
    )
    cfg.update(kwargs)
    return MaskedAutoencoderViT(**cfg)


def build_mae(params):
    """
    Costruisce il MAE da un dict di iperparametri (quello del config yaml o del
    checkpoint). Accetta sia 'in_channels' che 'in_chans' perche' il resto del
    progetto usa la prima forma e il MAE originale la seconda.
    """
    params = dict(params or {})

    if "in_channels" in params:
        params["in_chans"] = params.pop("in_channels")
    params.pop("out_channels", None)

    valid = {
        "img_size",
        "patch_size",
        "in_chans",
        "embed_dim",
        "depth",
        "num_heads",
        "decoder_embed_dim",
        "decoder_depth",
        "decoder_num_heads",
        "mlp_ratio",
        "norm_pix_loss",
        "latent_channels",
        "use_checkpoint",
    }
    unknown = set(params) - valid
    if unknown:
        raise ValueError(f"parametri MAE non riconosciuti: {sorted(unknown)}")

    return MaskedAutoencoderViT(**params)
