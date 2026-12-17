"""Replay a sealed model and stream cup contact refinement in frame order."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pgr.data.protocol import ROOT, SPHERE_CONFIG, read, write
from pgr.inference import prediction_record
from pgr.data.sofa import file_hash, load_cases
from pgr.training.checkpoint import restore


def _predict_cup(query, model, norm, cup, positions, rotations, forces):
    """Overlap the next GPU query with one pending CPU contact calculation."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = None
        for index in range(len(positions)):
            point = query.predict(model, norm, index)
            rotations[index] = point.object_rotation.cpu().numpy()
            x = point.q.cpu().numpy()
            residual = query.last_residual.double().cpu().numpy()
            if pending is not None:
                positions[index-1], forces[index-1] = pending.result()
            pending = worker.submit(cup.predict, index + 1, x, rotations[index], residual,
                                    query.projection_state == "projected")
        if pending is not None:
            positions[-1], forces[-1] = pending.result()


@torch.no_grad()
def replay(folder, replay_folder, query_factory, load_tables, update=42000, settings=None,
           split="validation", expected_seed=None):
    model, norm, payload, seal = restore(folder, update, "cuda:0")
    seed = payload["resolved_config"]["seed"]
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(f"Checkpoint seed {seed} differs from requested seed {expected_seed}")
    extra = {"seed": seed}
    model.eval().requires_grad_(False)
    cases, audit = load_cases(split, "cuda:0", settings)
    tables = load_tables("cuda:0")
    queries = query_factory(cases, norm, tables)
    point_data = None
    if any(query.cup_supported for query in queries.values()):
        from pgr.inference.cup import CupDecoder, point_tables
        point_data = point_tables(tables, ROOT / read(SPHERE_CONFIG / "release.json")["settling_table"])
        extra.update(contact_geometry="cup_point", residual_rule="supported",
                     projection="full_or_lateral_yaw_support", candidate_history="prior_mesh_query")
    if "sag_profile" in payload["resolved_config"]:
        profile = payload["resolved_config"]["sag_profile"]
        for query in queries.values():
            query.set_sag_profile(profile)
        extra["sag_profile"] = profile
    code_sha256 = file_hash(Path(__file__))
    dest = replay_folder / split / f"update_{update:06d}"
    for cid, query in queries.items():
        case_folder = dest / cid
        if prediction_record(case_folder).exists():
            continue
        case_folder.mkdir(parents=True, exist_ok=True)
        n = len(query.problem.X)
        cup = None
        if point_data is not None:
            raw = cases[cid].metadata["arrays"]
            cup = CupDecoder(raw.folder, raw.geometry, raw.record, point_data)
        dtype = np.float64 if cup else np.float32
        q = np.lib.format.open_memmap(case_folder / "positions.npy", mode="w+", dtype=dtype, shape=(650, n, 3))
        rotations = np.lib.format.open_memmap(case_folder / "rotations.npy", mode="w+", dtype=np.float64, shape=(650, 3, 3))
        forces = np.lib.format.open_memmap(case_folder / "force_on_sphere_N.npy", mode="w+", dtype=np.float64, shape=(650, 2, 3))
        begin = perf_counter()
        if cup is not None:
            _predict_cup(query, model, norm, cup, q, rotations, forces)
        else:
            for index in range(650):
                point = query.predict(model, norm, index)
                q[index] = point.q.cpu().numpy()
                rotations[index] = point.object_rotation.cpu().numpy()
                forces[index] = -query.last_forces.double().cpu().numpy()
        assert np.isfinite(q).all() and np.isfinite(rotations).all() and np.isfinite(forces).all()
        for array in (q, rotations, forces):
            array.flush()
        record = dict(prediction_mode="adjacent_mesh_queries" if cup else "one_shot",
                      object_surface=query.surface_spec, pi=query.pi_row, count=650,
                      frame_step=1, sequential_feedback=0, numeric_rescues=0, case=cid,
                      checkpoint_sha256=seal["checkpoint_sha256"], decoder_sha256=code_sha256,
                      loop_seconds=perf_counter() - begin, **extra)
        if hasattr(query, "release_residual"):
            record.update(contact_geometry="analytic_sphere", residual_rule=query.release_residual)
        if hasattr(query, "prior_hashes"):
            record["train_prior_sha256"] = query.prior_hashes
        (case_folder / "prediction.tmp").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        (case_folder / "prediction.tmp").rename(case_folder / "prediction.json")
        print("Fin Ray", update, cid, f"{record['loop_seconds']:.1f}s", flush=True)
    if not (dest / "verified_inputs.json").exists():
        write(dest / "verified_inputs.json", audit)
