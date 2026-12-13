import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import base
from object_surface import mesh_spec
from pgr.data.grip import ensure_reference
from pgr.data.contracts import Normalization
from pgr.losses.pgr import prepare_pgr_loss, prepared_pgr_loss

OUT = base.OUT
DEVICE = "cuda:0"
CHECKPOINTS = (4200, 14000, 28000, 42000)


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
    plan = base.schedule(dict(settings, seed=seed, updates=100*len(settings["train_ids"])))
    if seed == 11 and settings["train_ids"] == base.SPLITS["train_ids"] and plan != base.read(base.OUT / 'training_plan.json')['rows']:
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
          split_tail=False, contact_energy="off", energy_weights=None, sag_profile=None):
    settings = base.SPLITS if settings is None else settings
    kind = "cup" if settings.get("object_class") == "rigid_cup" else "sphere"
    if energy_weights is not None and (start or contact_energy == "off"):
        raise ValueError("Energy weights require a new energy training run")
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
    if sag_profile is not None:
        if start and config.get("sag_profile") != sag_profile:
            raise ValueError("Resume requires the original sag profile")
        config = dict(config, sag_profile=sag_profile)
    if config["seed"] != seed:
        raise ValueError("Initialization seed differs from the requested training seed")
    verify_pgr_config(config)
    if not start and base.parameter_digest(model) != base.read(source / "setup.json")["initial_digest"]:
        raise ValueError("Initial parameters do not match the seed's recorded digest")
    if start and config.get("split_tail", False) != split_tail:
        raise ValueError("Resume requires the original split_tail setting")
    if start and (config.get("contact_energy", "off") != contact_energy
                  or config.get("energy_geometry", kind) != kind):
        raise ValueError("Resume requires the original energy mode and geometry")
    opt_state = payload["optimizer_state"]
    if not start and split_tail:
        if opt_state["state"] or len(opt_state["param_groups"]) != 1:
            raise ValueError("Splitting requires a fresh single-group Adam initialization")
        model.split_force_tail()
        config = dict(config, split_tail=True)
        # Keep the source optimizer options and bind the enlarged parameter list.
        opt_state["param_groups"][0]["params"] = list(range(sum(1 for _ in model.parameters())))
    if not start and contact_energy != "off":
        from contact_energy import attach
        if opt_state["state"] or len(opt_state["param_groups"]) != 1:
            raise ValueError("Energy initialization requires fresh single-group Adam")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            attach(model, kind, contact_energy, energy_weights)
        config = dict(config, contact_energy=contact_energy, energy_geometry=kind,
                      energy_init_sha256=base.file_hash(energy_weights) if energy_weights else None)
        opt_state["param_groups"][0]["params"] = list(range(sum(1 for _ in model.parameters())))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(opt_state)
    if start and max((int(state["step"]) for state in optimizer.state.values()), default=-1) != start:
        raise ValueError("Adam step does not match the resume checkpoint")
    if not start and optimizer.state:
        raise ValueError("Expected a fresh Adam state at update 0")
    cases, audit = base.load_cases("train", DEVICE, settings)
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
                 object_surfaces={cid:q.surface_spec for cid,q in queries.items()},
                 pi={cid:q.pi_row for cid,q in queries.items()},
                 cache=dict(device_resident=True, representation="prepared_pgr_supervision", queries=len(plan)),
                 protocol_sha256=(base.file_hash(OUT / "protocol.json") if settings == base.SPLITS else
                                  base.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()), source_checkpoint_sha256=seal["checkpoint_sha256"],
                 code_sha256=base.file_hash(Path(__file__)), base_code_sha256=base.file_hash(Path(base.__file__)),
                 tables_manifest=json.loads(Path(tables_manifest or OUT / "tables_manifest.json").read_text(encoding="utf-8")),
                 projection_training=projection_training, quadratic=quadratic, split_tail=split_tail)
    if contact_energy != "off":
        setup.update(contact_energy=contact_energy, energy_geometry=kind,
                     energy_init_sha256=config.get("energy_init_sha256"))
    if "sag_profile" in config:
        setup["sag_profile"] = config["sag_profile"]
    if settings.get("object_class") == "rigid_cup":
        setup["normalization_train_ids"] = settings["train_ids"]
    if start:
        original = base.read(dest / "setup.json")
        previous = original.get("object_surfaces", {})
        # Older mesh runs omitted the default tessellation from the stored spec.
        # A stored "sphere" denotes the historical analytic training path.
        same_surfaces = previous.keys() == queries.keys() and all(
            spec["kind"] != "sphere"
            and mesh_spec(spec, queries[cid].raw[0, 18]) == queries[cid].surface_spec
            for cid, spec in previous.items()
        )
        if not same_surfaces or original.get("splits", base.SPLITS) != settings:
            raise ValueError("Resume requires the original object surfaces and dataset split")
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
def replay(folder, replay_folder, query_factory, load_tables, update=42000, settings=None, split="validation",
           contact_energy="off", energy_weights=None):
    model, norm, payload, seal = base.restore(folder, update, DEVICE)
    if contact_energy != "off" or energy_weights is not None:
        if split != "validation" or energy_weights is None or contact_energy == "off":
            raise ValueError("External energy weights require a mode and validation replay")
        from contact_energy import attach
        kind = "cup" if (settings or {}).get("object_class") == "rigid_cup" else "sphere"
        attach(model, kind, contact_energy, energy_weights)
    extra = {}
    if hasattr(model, "contact_energy"):
        import contact_energy as energy_module
        extra = dict(contact_energy=model.model_config["contact_energy"],
                     energy_geometry=model.contact_energy.kind,
                     energy_code_sha256=base.file_hash(Path(energy_module.__file__)),
                     external_energy_sha256=base.file_hash(energy_weights) if energy_weights else None)
    model.eval().requires_grad_(False)
    cases, audit = base.load_cases(split, DEVICE, settings)
    queries = query_factory(cases, norm, load_tables(DEVICE))
    if "sag_profile" in payload["resolved_config"]:
        profile = payload["resolved_config"]["sag_profile"]
        for query in queries.values():
            query.set_sag_profile(profile)
        extra["sag_profile"] = profile
    code_sha256 = base.file_hash(Path(__file__))
    dest = replay_folder / split / f"update_{update:06d}"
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
        record = dict(object_surface=query.surface_spec, pi=query.pi_row, count=650, frame_step=1, sequential_feedback=0, numeric_rescues=0, case=cid,
                      checkpoint_sha256=seal["checkpoint_sha256"], decoder_sha256=code_sha256,
                      loop_seconds=perf_counter() - begin, **extra)
        if hasattr(query, "release_residual"):
            record.update(contact_geometry="analytic_sphere", residual_rule=query.release_residual)
        if hasattr(query, "prior_hashes"):
            record["train_prior_sha256"] = query.prior_hashes
        (case_folder / "rollout.tmp").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        (case_folder / "rollout.tmp").rename(case_folder / "rollout.json")
        print("Fin Ray", update, cid, f"{record['loop_seconds']:.1f}s", flush=True)
    if not (dest / "verified_inputs.json").exists():
        base.write(dest / "verified_inputs.json", audit)
