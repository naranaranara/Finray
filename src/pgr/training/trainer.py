import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from hashlib import sha256
from pgr.data.protocol import CONFIG_DIR, DATA, SPHERE_CONFIG, SPLITS, grasp_criteria, read, write
from pgr.data.sofa import file_hash, load_cases
from pgr.training import checkpoint as checkpoint_module
from pgr.training.checkpoint import checkpoint, freeze, parameter_digest, restore
from pgr.geometry.object_surface import mesh_spec
from pgr.data.grip import ensure_reference
from pgr.data.contracts import Normalization
from pgr.losses.pgr import prepare_pgr_loss, prepared_pgr_loss

DEVICE = "cuda:0"
CHECKPOINTS = (4200, 14000, 28000, 42000)


def schedule(settings):
    rng = np.random.default_rng(settings["seed"])
    bounds = np.linspace(0, 650, 101, dtype=int)
    rounds = [[], []]
    for cid in settings["train_ids"]:
        for j, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            rounds[j % 2].append(dict(case=cid, query=int(rng.integers(start, stop))))
    rows = [block[i] for block in rounds for i in rng.permutation(len(block))]
    assert len({(row["case"], row["query"]) for row in rows}) == settings["updates"]
    return rows


@torch.no_grad()
def train_hold(model, queries, norm):
    model.eval()
    rows = []
    for cid, query in queries.items():
        folder = DATA / "cases" / cid
        criteria = grasp_criteria(folder)
        truth = read(folder / "source_metadata" / "outcome.json")
        center = query.problem.contact_context["sphere_reference_center_m"]
        offset = query.problem.X[query.sphere].double().mean(0) - center
        first = round(100 * criteria["hold_start_s"])
        last = round(100 * criteria["hold_end_s"])
        frames = range(first, last + 1)
        predicted = []
        for frame in frames:
            point = query.predict(model, norm, frame - 1)
            predicted.append(point.q[query.sphere].double().mean(0) - point.object_rotation @ offset)
        centers = torch.stack(predicted).cpu().numpy()
        origin = np.load(folder / "sphere_pose_xyz_xyzw.npy", mmap_mode="r")[0, :3]
        lift = float((centers[:, 0] - origin[0]).min())
        commands = np.load(folder / "base_command_xyz_m.npy", mmap_mode="r")[first:last+1].mean(1)
        relative = centers - commands
        drift = float(np.linalg.norm(relative - relative[0], axis=1).max())
        speed_start = round(100 * criteria["final_speed_window_start_s"])
        speed = float(np.linalg.norm(np.diff(centers, axis=0), axis=1)[speed_start-first-1:].max() / 0.01)
        success = (lift >= criteria["min_lift_height_m"] and drift <= criteria["max_hold_translation_drift_m"]
                   and speed <= criteria["max_final_second_speed_m_s"])
        rows.append(dict(case=cid, outcome="success" if success else "failure", fem=truth["outcome"],
                         hold_height_mm=lift*1000, fem_hold_height_mm=truth["min_hold_height_m"]*1000,
                         hold_drift_mm=drift*1000, final_speed_mm_s=speed*1000))
    matches = sum(row["outcome"] == row["fem"] for row in rows)
    error = float(np.mean([abs(row["hold_height_mm"] - row["fem_hold_height_mm"]) for row in rows]))
    return dict(matches=matches, cases=len(rows), hold_height_mae_mm=error,
                fit_screen_pass=matches == len(rows) and error <= 2., rows=rows)


def cup_normalization(cases):
    """Fit the surface adapter's state and control scales on cup TRAIN frames."""
    count, mean, m2 = 0, np.zeros(6), np.zeros(6)
    controls = []
    for cid, case in cases.items():
        raw = case.metadata["arrays"]
        if raw.record["split"] != "train" or raw.record["object_surface"]["kind"] != "cup":
            raise ValueError(f"Unexpected normalization input: {cid}")
        q, v = raw.state_arrays(0)
        for frame in range(raw.frames):
            if frame:
                previous = q
                q = raw.positions(frame)
                v = (q - previous) / raw.record["dt_s"]
            values = np.concatenate((q, v), axis=1).astype(np.float64)
            average = values.mean(0)
            delta = average - mean
            size = len(values)
            values -= average
            total = count + size
            m2 += np.einsum("ij,ij->j", values, values) + delta**2 * (count * size / total)
            mean += delta * (size / total)
            count = total
        controls.append(np.asarray(raw.arrays["controls"], dtype=np.float32).astype(np.float64))
    graph = np.concatenate(controls)
    std = np.r_[np.sqrt(np.maximum(m2 / count, 0)), np.zeros(3)]
    gm, gs = graph.mean(0), graph.std(0)
    std[std < 1e-8], gs[gs < 1e-8] = 1., 1.
    arrays = [np.r_[mean, np.zeros(3)], std, np.zeros(3), np.ones(3), gm, gs]
    return Normalization([torch.as_tensor(a, dtype=torch.float32) for a in arrays],
                         "finray_sofa_surface_v1").validate()

def plan_for(seed, settings):
    plan = schedule(dict(settings, seed=seed, updates=100*len(settings["train_ids"])))
    if seed == 11 and settings["train_ids"] == SPLITS["train_ids"] and plan != read(SPHERE_CONFIG / 'training_plan.json')['rows']:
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

def train(seed, dest, source, query_factory, load_tables, start=0, settings=None,
          arm="G_equilibrium_quadratic_full", tables_manifest=None, projection_training="on", quadratic="on",
          split_tail=False, sag_profile=None):
    settings = SPLITS if settings is None else settings
    if start:
        if start not in CHECKPOINTS[:-1]:
            raise ValueError(f"No remaining scheduled training after update {start}")
        trace = dest / f"training_{start:06d}_{CHECKPOINTS[-1]:06d}.jsonl"
        source = dest
        if trace.exists() or checkpoint(dest, CHECKPOINTS[-1]).exists():
            raise FileExistsError(trace)
    else:
        if dest.exists():
            raise FileExistsError(dest)
        trace = dest / "training.jsonl"
    model, norm, payload, seal = restore(source, start, DEVICE)
    config = payload["resolved_config"]
    if sag_profile is not None:
        if start and config.get("sag_profile") != sag_profile:
            raise ValueError("Resume requires the original sag profile")
        config = dict(config, sag_profile=sag_profile)
    if config["seed"] != seed:
        raise ValueError("Initialization seed differs from the requested training seed")
    verify_pgr_config(config)
    if not start and parameter_digest(model) != read(source / "setup.json")["initial_digest"]:
        raise ValueError("Initial parameters do not match the seed's recorded digest")
    if start and config.get("split_tail", False) != split_tail:
        raise ValueError("Resume requires the original split_tail setting")
    opt_state = payload["optimizer_state"]
    if not start and split_tail:
        if opt_state["state"] or len(opt_state["param_groups"]) != 1:
            raise ValueError("Splitting requires a fresh single-group Adam initialization")
        model.split_force_tail()
        config = dict(config, split_tail=True)
        # Keep the source optimizer options and bind the enlarged parameter list.
        opt_state["param_groups"][0]["params"] = list(range(sum(1 for _ in model.parameters())))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(opt_state)
    if start and max((int(state["step"]) for state in optimizer.state.values()), default=-1) != start:
        raise ValueError("Adam step does not match the resume checkpoint")
    if not start and optimizer.state:
        raise ValueError("Expected a fresh Adam state at update 0")
    cases, audit = load_cases("train", DEVICE, settings)
    if not start and settings.get("object_class") == "rigid_cup":
        norm = cup_normalization(cases).to(DEVICE)
    tables = load_tables(DEVICE)
    queries = query_factory(cases, norm, tables)
    if "sag_profile" in config:
        for query in queries.values():
            query.set_sag_profile(config["sag_profile"])
    plan = plan_for(seed, settings)
    # Retain only prepared supervision across plan cycles. The dense references
    # are needed once per query and the normal small device window can evict them.
    for case in cases.values():
        case.references.host = None
    loss_cache = {}
    setup = dict(arm=arm, seed=seed, input_audit=audit, splits=settings,
                 supervision="pgr_position", force_supervision=False, curvature_loss=False,
                 object_surfaces={cid:q.surface_spec for cid,q in queries.items()},
                 pi={cid:q.pi_row for cid,q in queries.items()},
                 cache=dict(device_resident=True, representation="prepared_pgr_supervision", queries=len(plan)),
                 protocol_sha256=(file_hash(SPHERE_CONFIG / "protocol.json") if settings == SPLITS else
                                  sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()), source_checkpoint_sha256=seal["checkpoint_sha256"],
                 code_sha256=file_hash(Path(__file__)), checkpoint_code_sha256=file_hash(Path(checkpoint_module.__file__)),
                 tables_manifest=json.loads(Path(tables_manifest or CONFIG_DIR / "tables_manifest.json").read_text(encoding="utf-8")),
                 projection_training=projection_training, quadratic=quadratic, split_tail=split_tail)
    if "sag_profile" in config:
        setup["sag_profile"] = config["sag_profile"]
    if settings.get("object_class") == "rigid_cup":
        setup["normalization_train_ids"] = settings["train_ids"]
    if start:
        original = read(dest / "setup.json")
        previous = original.get("object_surfaces", {})
        # Older mesh runs omitted the default tessellation from the stored spec.
        # A stored "sphere" denotes the historical analytic training path.
        same_surfaces = previous.keys() == queries.keys() and all(
            spec["kind"] != "sphere"
            and mesh_spec(spec, queries[cid].raw[0, 18]) == queries[cid].surface_spec
            for cid, spec in previous.items()
        )
        if not same_surfaces or original.get("splits", SPLITS) != settings:
            raise ValueError("Resume requires the original object surfaces and dataset split")
        resume_setup = dest / f"resume_{start:06d}_{CHECKPOINTS[-1]:06d}.json"
        if resume_setup.exists():
            raise FileExistsError(resume_setup)
        write(resume_setup, dict(start=start, end=CHECKPOINTS[-1], **setup))
    else:
        dest.mkdir(parents=True, exist_ok=False)
        write(dest / "setup.json", setup)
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
                freeze(dest, model, norm, config, optimizer, update, perf_counter() - begin)
                fit = train_hold(model, queries, norm)
                write(dest / f"train_fit_{update:06d}.json", fit)
                print(arm, seed, update, "TRAIN", fit["matches"], fit["hold_height_mae_mm"], flush=True)
                model.train()
            elif update % 1000 == 0:
                print(arm, seed, update, f"{perf_counter() - begin:.1f}s", flush=True)
