#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cosa cambia nell'ENS del SOLO autoencoder se i pixel nuvolosi del cubo non gli arrivano.

evaluate_ae_ens.py ricostruisce i frame target cosi' come sono, nuvole comprese. Qui si
fa lo stesso su uno o piu' split, ma PRIMA di darli all'autoencoder ogni pixel nuvoloso
(maschera dell'ENS: probabilita' di nuvola >= soglia) viene sostituito, banda per banda,
dalla MEDIANA dello stesso pixel sugli istanti senza nuvole dello stesso cubo (con un
numero pari di istanti validi, la media dei due centrali). I pixel che non hanno nessun
istante valido restano come sono: sono comunque fuori da tutte le metriche. La
ricostruzione si confronta poi con il target ORIGINALE, con la stessa maschera e lo stesso
scoring di evaluate_ae_ens.py. Con la linea di base (le stesse ricostruzioni senza
sostituzione, calcolate nello stesso giro: stessi cubi, stesso seed del rumore di OLS) si
legge l'effetto, sottopunteggio per sottopunteggio.

Perche': l'ipotesi e' che l'EMD sia il sottopunteggio che abbassa di piu' l'ENS
dell'autoencoder, perche' la CDF della predizione conta TUTTI gli istanti e quella del
target solo i validi (src/utils/ens_metrics.py, emd_score): un autoencoder che ricostruisce
fedelmente le nuvole aggiunge alla predizione valori che nel target non ci sono. Se
togliendole dall'ingresso l'EMD sale molto, l'ipotesi e' confermata, e vale la pena
addestrare un autoencoder che non le veda (autoencoder.loss_pixels=valid).

ATTENZIONE: e' una diagnostica con l'oracolo, non un risultato da riportare. La maschera e
la mediana vengono dal target stesso, che un modello previsionale non ha: dice quanto
potrebbe guadagnare l'ENS se le nuvole non entrassero, non quanto guadagna un modello.

    python src/scripts/evaluate_ae_ens_emd.py --model [date] --split iid

Gli argomenti sono quelli di evaluate_ae_ens.py (--model, --split, --checkpoint, --subset,
--max-cubes, --num-samples, ...; vedi --help), piu':
--no-baseline   non calcola le ricostruzioni senza sostituzione (meta' del tempo, ma niente
                differenze: si confronta a mano con il json di evaluate_ae_ens.py)

La maschera nuvole e' indispensabile: --no-cloud-mask non e' ammesso.

Output, in registry/outputs/autoencoder/<run>/results/statistics/
    metrics_results_medianfill_<split>_K_<K>.json   aggregati di entrambe le versioni,
                                                    differenze, pixel sostituiti, per cubo
    metrics_results_medianfill_<split>_K_<K>.csv    una riga per cubo e per versione
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# evaluate_ae_ens.py (e con lui inference_visualization.py ed evaluate_ens.py) sta nella
# stessa cartella; importarlo mette anche la root del progetto e src/model su sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_ae_ens as base  # noqa: E402
import evaluate_ens as ens  # noqa: E402
import inference_visualization as viz  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from accelerate.utils import set_seed  # noqa: E402

from src.utils import ens_metrics as em  # noqa: E402

log = logging.getLogger("evaluate_ae_ens_emd")

BASELINE, FILLED = "baseline", "median_fill"
CSV_FIELDS = ["cube", "variant", "MAE", "MSE", "MAD", "OLS", "EMD", "SSIM", "SSIM_RAW", "ENS",
              "N_MAE", "valid_fraction", "sample"]
# righe della tabella, nell'ordine in cui si leggono
REPORT_ROWS = (("ENS", "ENS EarthNetScore"), ("MAD", "  MAD  valore"), ("OLS", "  OLS  trend"),
               ("EMD", "  EMD  distribuzione"), ("SSIM", "  SSIM percettiva"),
               ("SSIM_RAW", "SSIM grezza (fuori ENS)"), ("N_MAE", "N-MAE NDVI"),
               ("MAE", "MAE pixel validi"), ("MSE", "MSE pixel validi"))


# ===========================================================================
# 1. La sostituzione
# ===========================================================================
def median_fill(target: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    """
    target (T, C, H, W), valid (T, 1, H, W) bool, True = pixel senza nuvole.

    Ritorna (target con i pixel nuvolosi sostituiti, pixel-istante sostituiti, pixel-istante
    nuvolosi lasciati com'erano). Un pixel nuvoloso (t, h, w) prende, per ogni banda, la
    mediana di quella banda in (h, w) sugli istanti validi del cubo; la stessa mediana
    vale per tutti gli istanti nuvolosi del pixel. Con un numero pari n di istanti validi
    e' la media dei due centrali; senza nessun istante valido il pixel resta com'e'.
    """
    t, c = target.shape[0], target.shape[1]
    keep = valid.expand_as(target)
    ordered, _ = torch.where(keep, target, torch.full_like(target, float("inf"))).sort(dim=0)

    n_valid = valid.sum(dim=0, keepdim=True)                                   # (1, 1, H, W)
    lower = torch.div((n_valid - 1).clamp_min(0), 2, rounding_mode="floor")
    upper = torch.div(n_valid, 2, rounding_mode="floor").clamp_max(t - 1)
    median = 0.5 * (ordered.gather(0, lower.expand(1, c, -1, -1))
                    + ordered.gather(0, upper.expand(1, c, -1, -1)))           # (1, C, H, W)

    fillable = (~valid) & (n_valid > 0)                                        # (T, 1, H, W)
    filled = torch.where(fillable.expand_as(target), median.expand_as(target), target)
    n_filled = int(fillable.sum())
    return filled, n_filled, int((~valid).sum()) - n_filled


# ===========================================================================
# 2. Valutazione di uno split
# ===========================================================================
def score_variant(recons: Sequence[torch.Tensor], target: torch.Tensor, cloud: torch.Tensor,
                  cube_paths: Sequence[str], lo: np.ndarray, hi: np.ndarray, args,
                  variant: str) -> List[Dict[str, object]]:
    """Una riga per cubo di un batch: ENS e sottopunteggi, MAE e MSE dello stesso campione."""
    rows = em.score_batch(recons, target, cloud, cube_paths, lo, hi, args.ssim_data_range,
                          args.scoring, args.seed)
    for b, row in enumerate(rows):
        targ_cube = em.to_cube(target[b], lo, hi)
        mask_cube = em.to_mask(cloud[b], targ_cube.shape)
        sq = (base.squared_error_sum(em.to_cube(recons[row["sample"]][b], lo, hi), targ_cube,
                                     mask_cube) if row["sample"] >= 0 else 0.0)
        row["variant"] = variant
        row["mse_sum"] = sq
        row["MAE"] = row["P_MAE"]
        row["MSE"] = sq / row["p_count"] if row["p_count"] else None
    return rows


def aggregate_variant(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Gli aggregati di evaluate_ae_ens.py: sottopunteggi mediati, ENS armonica, MAE e MSE pesati."""
    agg = em.aggregate(rows)
    p_count = sum(int(r["p_count"]) for r in rows)
    agg["MAE"] = agg.pop("P_MAE")
    agg["MSE"] = sum(float(r["mse_sum"]) for r in rows) / p_count if p_count else None
    return agg


def evaluate_split(spec: viz.SplitSpec, args, cfg, run_dir: Path, ckpt: Path, ae_info: Dict,
                   vae: torch.nn.Module, device: torch.device) -> Dict[str, object]:
    """Ricostruisce i cubi dello split con e senza la sostituzione, calcola le metriche, salva."""
    if not args.cloud_mask:
        raise SystemExit("evaluate_ae_ens_emd.py ha bisogno della maschera nuvole: "
                         "--no-cloud-mask non e' ammesso")
    n_context, n_target = viz.split_windows(spec, cfg)

    t_data = time.time()
    split = ens.build_split(spec, cfg, args, n_context, n_target)
    dataset, loader = ens.build_loader(cfg, split, args, n_context, n_target,
                                       int(cfg.data.params.T))
    n_cubes = len(split.files)
    log.info(f"[{spec.name}] {split.desc}: {n_cubes} cubi, {n_target} frame target "
             f"(sequenza {n_context + n_target}), batch {loader.batch_size}")
    t_data = time.time() - t_data

    p = cfg.data.params
    lo, hi = (a.reshape(-1).astype(np.float32)
              for a in viz.load_highres_stats(p.stats_json, p.stats_time_key, p.n_channels))
    chunk = int(cfg.autoencoder.batch_size)
    sample_posterior = args.num_samples > 1

    set_seed(args.seed)
    np.random.seed(args.seed)

    rows: Dict[str, List[Dict[str, object]]] = {BASELINE: [], FILLED: []}
    cloudy = replaced = unfillable = pixel_instants = 0
    t0 = time.time()

    for batch in loader:
        cube_paths = batch["cube_path"]
        cloud = batch.pop("cloud_mask", None)
        if cloud is None:
            raise SystemExit(f"[{spec.name}] il dataloader non ha dato la maschera nuvole")
        target = batch["imgs"][:, -n_target:].to(device=device, dtype=torch.float32)
        if target.shape[1] != n_target or target.shape[2] != int(p.n_channels):
            raise SystemExit(f"[{spec.name}] attesi {n_target} frame x {p.n_channels} bande, "
                             f"ottenuti {tuple(target.shape)}")

        valid = (cloud.to(device)[:, -n_target:] > 0.5)                         # (B, T, 1, H, W)
        filled = []
        for b in range(target.shape[0]):
            cube, n_filled, n_left = median_fill(target[b], valid[b])
            filled.append(cube)
            replaced += n_filled
            unfillable += n_left
            cloudy += n_filled + n_left
            pixel_instants += valid[b].numel()
        filled = torch.stack(filled)

        with torch.no_grad():
            recon_fill = [base.reconstruct(vae, filled, chunk, sample_posterior)
                          for _ in range(args.num_samples)]
            recon_base = ([] if args.no_baseline else
                          [base.reconstruct(vae, target, chunk, sample_posterior)
                           for _ in range(args.num_samples)])
        target, cloud = target.cpu(), cloud[:, -n_target:].cpu()

        for variant, recons in ((FILLED, recon_fill), (BASELINE, recon_base)):
            if recons:
                rows[variant] += score_variant(recons, target, cloud, cube_paths, lo, hi, args,
                                               variant)

        done = len(rows[FILLED])
        if done % max(loader.batch_size * 5, 1) == 0 or done == n_cubes:
            rate = (time.time() - t0) / max(done, 1)
            log.info(f"[{spec.name}] {done}/{n_cubes} cubi ({rate:.2f} s/cubo, "
                     f"~{rate * (n_cubes - done) / 60:.1f} min alla fine)")

    if not rows[FILLED]:
        raise SystemExit(f"[{spec.name}] nessun cubo valutato.")

    aggregates = {variant: aggregate_variant(r) for variant, r in rows.items() if r}
    delta = ({k: (aggregates[FILLED][k] - aggregates[BASELINE][k])
              if aggregates[FILLED][k] is not None and aggregates[BASELINE][k] is not None else None
              for k in dict(REPORT_ROWS)} if BASELINE in aggregates else None)

    epoch = ae_info.get("epoch")
    payload = {
        "run": {
            "model": run_dir.name,
            "type": "ae",
            "experiment": "cloudy pixels of the input replaced by the median of the cloud-free instants",
            "run_dir": run_dir.as_posix(),
            "checkpoint": ckpt.name,
            "epoch": None if epoch is None else int(epoch) + 1,
            "split": spec.name,
            "sample_pool": split.desc,
            "selection": ("subset" if args.subset else "max_cubes" if args.max_cubes else "all"),
            "n_context": n_context,
            "n_target": n_target,
            "n_cubes": len(rows[FILLED]),
            "n_cubes_skipped": sum(1 for r in rows[FILLED] if r["ENS"] is None),
            "n_samples": int(args.num_samples),
            "latent": "posterior sample" if sample_posterior else "posterior mean",
            "seed": args.seed,
            "device": str(device),
            "resize": int(p.resize),
            "stats_json": str(p.stats_json),
            "elapsed_s": round(time.time() - t0 + t_data, 1),
        },
        "fill": {
            "pixel_instants": pixel_instants,
            "cloudy": cloudy,
            "cloudy_fraction": cloudy / max(pixel_instants, 1),
            "replaced": replaced,
            "left_as_they_were": unfillable,
            "note": "left_as_they_were: pixels cloudy at every instant of the cube",
        },
        "scoring": {
            "mode": args.scoring,
            "cloud_prob_threshold": float(args.cloud_prob_threshold),
            "cloud_prob_scale": float(args.cloud_prob_scale),
            "ssim_data_range": float(args.ssim_data_range),
            "oracle": "mask and median come from the target itself: a diagnostic, not a forecast",
        },
        "aggregate": {**aggregates, **({"delta": delta} if delta else {})},
        "per_cube": rows[BASELINE] + rows[FILLED],
    }

    out_dir = run_dir / "results" / em.STATISTICS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"metrics_results_medianfill_{spec.name}_K_{args.num_samples}{ens.selection_suffix(args)}"
    json_path, csv_path = out_dir / f"{stem}.json", out_dir / f"{stem}.csv"
    viz.write_json(str(json_path), payload)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in payload["per_cube"]:
            writer.writerow({k: row.get(k) for k in CSV_FIELDS})

    print_report(payload)
    log.info(f"[out] {json_path}")
    log.info(f"[out] {csv_path}")
    return payload


# ===========================================================================
# 3. Report
# ===========================================================================
def print_report(payload: Dict[str, object]) -> None:
    run, fill, agg = payload["run"], payload["fill"], payload["aggregate"]
    fmt = lambda v, d=4: "n/d" if v is None else f"{v:.{d}f}"  # noqa: E731
    has_base = BASELINE in agg

    print()
    print("=" * 74)
    print(f"  autoencoder {run['model']}  |  split {str(run['split']).upper()}")
    print(f"  checkpoint {run['checkpoint']} (epoca {run['epoch']}), {run['n_cubes']} cubi, "
          f"{run['n_target']} frame target, K={run['n_samples']}")
    print("  ingresso: pixel nuvolosi sostituiti dalla mediana degli istanti validi (ORACOLO)")
    print("=" * 74)
    print(f"  pixel-istante nuvolosi   {fill['cloudy_fraction']:.1%}  "
          f"(sostituiti {fill['replaced']}, lasciati {fill['left_as_they_were']})")
    print()
    header = f"  {'':26s}{'median_fill':>13s}"
    if has_base:
        header += f"{'baseline':>13s}{'differenza':>13s}"
    print(header)
    for key, label in REPORT_ROWS:
        digits = 6 if key in ("MAE", "MSE") else 4
        line = f"  {label:26s}{fmt(agg[FILLED][key], digits):>13s}"
        if has_base:
            d = agg["delta"][key]
            line += (f"{fmt(agg[BASELINE][key], digits):>13s}"
                     f"{('n/d' if d is None else f'{d:+.{digits}f}'):>13s}")
        print(line)
    print()


def print_comparison(payloads: Sequence[Dict[str, object]]) -> None:
    """Tabella di confronto fra split: ENS ed EMD con e senza sostituzione."""
    width = max(len(str(p["run"]["split"])) for p in payloads)
    fmt = lambda v: "n/d" if v is None else f"{v:.4f}"  # noqa: E731
    print()
    print(f"{'split':{width}s} {'cubi':>5s} {'nuvolosi':>9s} {'ENS':>8s} {'ENS base':>9s} "
          f"{'EMD':>8s} {'EMD base':>9s}")
    for p in payloads:
        agg, run = p["aggregate"], p["run"]
        base_agg = agg.get(BASELINE, {})
        print(f"{str(run['split']):{width}s} {run['n_cubes']:5d} "
              f"{p['fill']['cloudy_fraction']:9.1%} {fmt(agg[FILLED]['ENS']):>8s} "
              f"{fmt(base_agg.get('ENS')):>9s} {fmt(agg[FILLED]['EMD']):>8s} "
              f"{fmt(base_agg.get('EMD')):>9s}")
    print()


def build_parser():
    parser = base.build_parser()
    parser.description = ("ENS del solo autoencoder con i pixel nuvolosi dell'ingresso sostituiti "
                          "dalla mediana degli istanti validi (diagnostica con l'oracolo), "
                          "confrontata con le ricostruzioni senza sostituzione.")
    parser.add_argument("--no-baseline", action="store_true",
                        help="non ricostruisce anche i cubi senza sostituzione (meta' del "
                             "tempo, ma niente differenze nel report)")
    return parser


if __name__ == "__main__":
    base.main(build_parser(), evaluate_split, print_comparison)
