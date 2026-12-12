from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dataset_config import grasp_criteria
from pgr.data.contracts import Normalization
from pgr.data.sofa import inputs, file_hash, load_case, read_manifest, verify_files
from pgr.geometry.grip import build_contact_edges
from pgr.training.sofa import initialize
from pgr.training.checkpoint import save, parameter_digest
OUT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FINRAY_DATA", OUT.parent / "data" / "finray_sofa_settled_floor_v2"))
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False)
SPLITS = read(OUT / "protocol.json")
PI_SHA256 = "720a69b51af2524de3dc378623b575c30301c8701dac17c030d62e3868ae29be"
def pi_table():
    path = OUT / "pi_values.json"
    assert sha256(path.read_bytes()).hexdigest() == PI_SHA256
    return {row["case"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}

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


def load_partition(settings, split, device):
    manifest = read_manifest(DATA)
    ids = settings[f"{split}_ids"]
    if split in ("validation", "test"):
        assert ids == manifest["split"][split]
    else:
        assert ids and len(set(ids)) == len(ids) and set(ids) <= set(manifest["split"][split])
    assert not set(settings["train_ids"]) & set(settings["validation_ids"])
    assert not set(settings["train_ids"]) & set(settings.get("test_ids", ()))
    records = {r["condition_id"]: r for r in manifest["cases"]}
    audit = verify_files(DATA, manifest, ids)
    return {cid: load_case(DATA, records[cid], device, cache_references_on_cpu=split=="train")
            for cid in ids}, audit

class LiftFiLM(nn.Module):
    def __init__(self, norm, width):
        super().__init__()
        self.norm = norm
        self.affine = nn.Linear(3, 2 * width)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
        self.lift_inputs = None

    def forward(self, nodes):
        scale, shift = self.affine(self.lift_inputs).chunk(2, dim=-1)
        return self.norm(nodes) * (1 + scale) + shift


def model_for(config, norm):
    model = initialize(config, norm)
    width = config["width"]
    model.input_norm = LiftFiLM(model.input_norm, width)
    model.node_norms = nn.ModuleList(LiftFiLM(norm_layer, width) for norm_layer in model.node_norms)
    model.to(norm.values[0].device)
    model.model_config["matched_lift_film"] = True
    if config.get("split_tail", False):
        model.split_force_tail()
    if config.get("contact_energy", "off") != "off":
        from contact_energy import attach
        attach(model, config["energy_geometry"], config["contact_energy"])
    return model


def load_cases(split, device, settings=None):
    # Test is loaded only through an explicit replay request with test_ids.
    if split not in ("train", "validation", "test") or (split == "test" and not (settings or {}).get("test_ids")):
        raise ValueError(split)
    cases, audit = load_partition(SPLITS if settings is None else settings, split, device)
    return cases, audit


def checkpoint(folder, update):
    return folder / f"update_{update:06d}.pt"


def freeze(folder, model, norm, config, optimizer, update, seconds):
    path = checkpoint(folder, update)
    if path.exists():
        raise FileExistsError(path)
    save(path, model, norm, config, optimizer, update)
    seal = dict(update=update, checkpoint_sha256=file_hash(path), seconds=seconds)
    write(path.with_suffix(".json"), seal)
    return seal


def restore(folder, update, device):
    path = checkpoint(folder, update)
    seal = read(path.with_suffix(".json"))
    assert file_hash(path) == seal["checkpoint_sha256"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["step"] == update
    norm = Normalization(payload["normalization"], payload["input_schema"]).to(device, torch.float32)
    model = model_for(payload["resolved_config"], norm)
    assert payload["model_config"] == model.model_config
    model.load_state_dict(payload["model_state"])
    return model, norm, payload, seal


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

class DirectQueries:
    def __init__(self, problem, initial, conditions):
        self.problem = problem
        self.initial = initial.detached()
        self.conditions = conditions
        origin = conditions[0].graph_features
        self.origin_time = float(origin[0])
        if self.origin_time != 0.:
            raise ValueError("Direct queries require the recorded zero origin")
        self.origin_command = origin[3:9].clone()


    def condition(self, index):
        if not 0 <= index < len(self.conditions):
            raise IndexError(index)
        endpoint = self.conditions[index]
        graph = endpoint.graph_features.clone()
        graph[0] = self.origin_time
        graph[2] = graph[1] - graph[0]
        graph[3:9] = self.origin_command
        return replace(endpoint, graph_features=graph, dt=float(graph[2]))


    def __len__(self):
        return len(self.conditions)

class MatchedQueries(DirectQueries):
    def __init__(self, case, row, norm):
        super().__init__(case.problem, case.initial, case.conditions)
        self.sphere = (self.problem.body_id == 2).nonzero(as_tuple=True)[0]
        self.world = build_contact_edges(
            self.initial.q, self.problem.body_id, self.problem.world_radius, max_neighbors=32
        )
        self.node, _, self.reference, _, self.scale = inputs(
            self.problem, self.initial, self.condition(0), norm
        )
        raw = torch.stack([c.graph_features for c in self.conditions])
        raw[:, 0] = self.origin_time
        raw[:, 2] = raw[:, 1] - raw[:, 0]
        raw[:, 3:9] = self.origin_command
        self.durations = raw[:, 2].cpu().tolist()
        self.raw = raw
        self.graphs = (raw - norm.values[4]) / norm.values[5]
        self.delta = raw[:, 9:15].reshape(-1, 2, 3) - self.origin_command.reshape(2, 3)
        commands = raw[:, (9, 12)].double().mean(1) - self.origin_command[[0, 3]].double().mean()
        pi, gate = row["pi"], row["gate"]
        self.conditioning = torch.stack((
            torch.full_like(commands, pi / (1 + pi)),
            torch.full_like(commands, gate),
            commands / 0.02,
        ), dim=1).to(self.node)
        self.offset = commands.cpu().tolist() if gate else [0.] * len(self.conditions)
        self.finger_roles = self.problem.body_id < 2
        self.finger_index = self.problem.body_id.clamp(max=1)
