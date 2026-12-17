"""Shared inputs for the Fin Ray training and prediction commands."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from pgr.data.protocol import CONFIG_DIR, DATA, SPLITS, load_protocol, read
from pgr.data.sofa import file_hash
from pgr.inference.queries import make_queries


def load_tables(device, surface_dir, quadratic_dir, manifest_path=None, *, point_contact=False):
    manifest = read(manifest_path or CONFIG_DIR / "tables_manifest.json")
    tables = []
    for side, entry in manifest.items():
        surface = surface_dir / f"force_decoder_tables_{side}.npz"
        curvature = quadratic_dir / f"{side}.npz"
        for path, digest in ((surface, entry["sha256"]), (curvature, entry["quadratic_sha256"])):
            if file_hash(path) != digest:
                raise ValueError(f"Unexpected mechanics table: {path}")
        with np.load(surface) as data:
            matrix, sag = data["G"], data["x_sag_surface"]
            tables.append(dict(G=torch.as_tensor(matrix, device=device),
                               x_sag=torch.as_tensor(sag, device=device, dtype=torch.float32),
                               obs_local=torch.as_tensor(data["obs_local"], device=device)))
            if point_contact:
                tables[-1].update(point_G=matrix, point_sag=sag)
    return tables


def input_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", required=True, type=int, choices=(11, 23, 47))
    parser.add_argument("--surface-dir", required=True, type=Path)
    parser.add_argument("--quadratic-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--object-surfaces", type=Path,
                        help="JSON mapping condition IDs (or default) to rigid surface specifications")
    parser.add_argument("--dataset-protocol", type=Path,
                        help="Split protocol with train_ids/validation_ids, or the prepared cup manifest.json")
    parser.add_argument("--tables-manifest", type=Path,
                        help="SHA-256 manifest of the mechanics tables (defaults to configs/tables_manifest.json)")
    parser.add_argument("--quadratic", choices=("on", "off"), default="on",
                        help="off uses the linear sag-state shape response (ablation)")
    return parser


def inputs(args, parser, *, project_in_training=True):
    settings = load_protocol(args.dataset_protocol) if args.dataset_protocol else SPLITS
    if settings.get("object_class") == "rigid_cup" and args.dataset_protocol.resolve() != (DATA / "manifest.json").resolve():
        parser.error("Use the manifest.json from FINRAY_DATA for the cup run")
    surfaces = read(args.object_surfaces) if args.object_surfaces else None
    tables = partial(load_tables, surface_dir=args.surface_dir, quadratic_dir=args.quadratic_dir,
                     manifest_path=args.tables_manifest)
    queries = partial(make_queries, quadratic_dir=args.quadratic_dir, object_surfaces=surfaces,
                      tables_manifest=args.tables_manifest,
                      project_in_training=project_in_training,
                      quadratic=args.quadratic == "on")
    torch.set_num_threads(2)
    return settings, queries, tables
