import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import base
from pgr.data.grip import ensure_reference
from pgr.losses.pgr import prepare_pgr_loss, prepared_pgr_loss

OUT = base.OUT
DEVICE = "cuda:0"
CHECKPOINTS = (4200, 14000, 28000, 42000)

def plan_for(seed):
    plan = base.schedule(dict(base.SPLITS, seed=seed, updates=1400))
    if seed == 11 and plan != base.read(base.OUT / 'training_plan.json')['rows']:
        raise ValueError('The seed 11 query order differs from the frozen plan')
    return plan


def verify_pgr_config(config):
    expected = dict(lambda_position=3., lambda_prg=.5, closing_weight=1., learning_rate=1e-4, gradient_clip=1.)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('The source PGR configuration does not match the frozen study')

@torch.no_grad()
def prepare_endpoint(case, norm, index, config):
    ref = ensure_reference(case, index)
    target = case.targets[index]
    return prepare_pgr_loss(
        position_like=target.next_q, target_position=target.next_q, current_position=ref.anchor_q,
        position_std=norm.values[1][:3], node_mask=target.node_mask,
        pair_opponent_offset=ref.opponent_offset, pair_weight=ref.weight, pair_gap=ref.gap,
        pair_normal=ref.normal, pair_active_radius=ref.active_radius, pair_valid=ref.valid,
        lambda_prg=config["lambda_prg"],
    )

def train(seed, dest, source, query_factory, load_tables, start=0):
    arm = "G_equilibrium_quadratic_full"
    if start:
        if start not in CHECKPOINTS[:-1]:
            raise ValueError(f"No remaining scheduled training after update {start}")
        trace = dest / f"training_{start:06d}_{CHECKPOINTS[-1]:06d}.jsonl"
        source = dest
        if trace.exists() or base.checkpoint(dest, CHECKPOINTS[-1]).exists():
            raise FileExistsError(trace)
    else:
        if dest.exists():
            raise FileExistsError(dest)
        trace = dest / "training.jsonl"
    model, norm, payload, seal = base.restore(source, start, DEVICE)
    config = payload["resolved_config"]
    if config["seed"] != seed:
        raise ValueError("Initialization seed differs from the requested training seed")
    verify_pgr_config(config)
    if not start and base.parameter_digest(model) != base.read(source / "setup.json")["initial_digest"]:
        raise ValueError("Initial parameters do not match the seed's recorded digest")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(payload["optimizer_state"])
    if start and max((int(state["step"]) for state in optimizer.state.values()), default=-1) != start:
        raise ValueError("Adam step does not match the resume checkpoint")
    if not start and optimizer.state:
        raise ValueError("Expected a fresh Adam state at update 0")
    cases, audit = base.load_cases("train", DEVICE)
    tables = load_tables(DEVICE)
    queries = query_factory(cases, norm, tables)
    plan = plan_for(seed)
    # Retain only prepared supervision across plan cycles. The dense references
    # are needed once per query and the normal small device window can evict them.
    for case in cases.values():
        case.references.host = None
    loss_cache = {}
    setup = dict(arm=arm, seed=seed, input_audit=audit,
                 cache=dict(device_resident=True, representation="prepared_pgr_supervision", queries=len(plan)),
                 protocol_sha256=base.file_hash(OUT / "protocol.json"), source_checkpoint_sha256=seal["checkpoint_sha256"],
                 code_sha256=base.file_hash(Path(__file__)), base_code_sha256=base.file_hash(Path(base.__file__)),
                 tables_manifest=json.loads((OUT / "tables_manifest.json").read_text(encoding="utf-8")))
    if start:
        resume_setup = dest / f"resume_{start:06d}_{CHECKPOINTS[-1]:06d}.json"
        if resume_setup.exists():
            raise FileExistsError(resume_setup)
        base.write(resume_setup, dict(start=start, end=CHECKPOINTS[-1], **setup))
    else:
        dest.mkdir(parents=True, exist_ok=False)
        base.write(dest / "setup.json", setup)
    begin = perf_counter()
    model.train()
    with trace.open("x", encoding="utf-8") as stream:
        for update in range(start + 1, CHECKPOINTS[-1] + 1):
            row = plan[(update - 1) % len(plan)]
            cid, index = row["case"], row["query"]
            optimizer.zero_grad(set_to_none=True)
            point = queries[cid].predict(model, norm, index)
            key = cid, index
            supervision = loss_cache.get(key)
            if supervision is None:
                supervision = prepare_endpoint(cases[cid], norm, index, config)
                loss_cache[key] = supervision
            loss, values = prepared_pgr_loss(point.q, supervision, config["lambda_prg"], config["closing_weight"])
            loss = config["lambda_position"] * loss
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=False)
            scalars = torch.stack((loss.detach(), values["base_position_loss"], gradient))
            force = queries[cid].last_forces.detach()
            blocks = (scalars, force.flatten())
            telemetry = torch.cat(blocks).tolist()
            loss_value, position, norm_value = telemetry[:3]
            if not np.isfinite([loss_value, position, norm_value]).all():
                raise FloatingPointError(f"Nonfinite loss or gradient at update {update}")
            optimizer.step()
            forces = [telemetry[3:6], telemetry[6:9]]
            record = dict(update=update, **row, loss=loss_value, position=position, grad=norm_value,
                          force_on_finger_N=forces)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            if update in CHECKPOINTS:
                stream.flush()
                base.freeze(dest, model, norm, config, optimizer, update, perf_counter() - begin)
                fit = base.train_hold(model, queries, norm)
                base.write(dest / f"train_fit_{update:06d}.json", fit)
                print(arm, seed, update, "TRAIN", fit["matches"], fit["hold_height_mae_mm"], flush=True)
                model.train()
            elif update % 1000 == 0:
                print(arm, seed, update, f"{perf_counter() - begin:.1f}s", flush=True)

@torch.no_grad()
def replay(folder, replay_folder, query_factory, load_tables, update=42000):
    model, norm, _, seal = base.restore(folder, update, DEVICE)
    model.eval().requires_grad_(False)
    cases, audit = base.load_cases("validation", DEVICE)
    queries = query_factory(cases, norm, load_tables(DEVICE))
    code_sha256 = base.file_hash(Path(__file__))
    dest = replay_folder / "validation" / f"update_{update:06d}"
    for cid, query in queries.items():
        case_folder = dest / cid
        if (case_folder / "rollout.json").exists():
            continue
        case_folder.mkdir(parents=True, exist_ok=True)
        n = len(query.problem.X)
        q = np.lib.format.open_memmap(case_folder / "positions.npy", mode="w+", dtype=np.float32, shape=(650, n, 3))
        rotations = np.lib.format.open_memmap(case_folder / "rotations.npy", mode="w+", dtype=np.float64, shape=(650, 3, 3))
        forces = np.lib.format.open_memmap(case_folder / "force_on_sphere_N.npy", mode="w+", dtype=np.float64, shape=(650, 2, 3))
        begin = perf_counter()
        for index in range(650):
            point = query.predict(model, norm, index)
            q[index] = point.q.cpu().numpy()
            rotations[index] = point.object_rotation.cpu().numpy()
            forces[index] = -query.last_forces.double().cpu().numpy()
        assert np.isfinite(q).all() and np.isfinite(rotations).all() and np.isfinite(forces).all()
        for array in (q, rotations, forces):
            array.flush()
        record = dict(count=650, frame_step=1, sequential_feedback=0, numeric_rescues=0, case=cid,
                      checkpoint_sha256=seal["checkpoint_sha256"], decoder_sha256=code_sha256,
                      loop_seconds=perf_counter() - begin)
        (case_folder / "rollout.tmp").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        (case_folder / "rollout.tmp").rename(case_folder / "rollout.json")
        print("Fin Ray", update, cid, f"{record['loop_seconds']:.1f}s", flush=True)
    if not (dest / "verified_inputs.json").exists():
        base.write(dest / "verified_inputs.json", audit)
