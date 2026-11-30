"""Train and replay the matched lift-offset comparison on the existing splits."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
DIRECT = RUNS / "finray_direct_pgr"
PRIOR = RUNS / "finray_direct_pgr_pi_prior"
sys.path[:0] = [str(DIRECT), str(PRIOR)]

from arm import FingerPriorQueries, pi_table
from query import DirectQueries
from replay import save_query_trajectory
from train import (
    DATA, boundary_error, file_hash, load, load_partition, loss_for_endpoint,
    parent_checkpoint, read, save, schedule, write,
)
from pgr.data.contracts import Normalization
from pgr.data.sofa import inputs, normalization_from_train
from pgr.geometry.grip import build_contact_edges
from pgr.inference_sofa import _sphere_residual_step
from pgr.training.checkpoint import parameter_digest
from pgr.training.sofa import initialize

SETUP = read(OUT / "protocol.json")
SPLITS = read(DIRECT / "protocol.json")
ARMS = ("input", "output")
INITIAL = SETUP["initial_updates"]
MAXIMUM = SETUP["maximum_updates"]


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
    model.checkpoint_processors = False  # Same arithmetic; avoids rematerializing the six rounds.
    model.model_config["matched_lift_film"] = True
    return model


class MatchedQueries(DirectQueries):
    """Cache model inputs determined solely by the shared origin and known commands."""

    def __init__(self, case, row, arm, norm):
        super().__init__(case.problem, case.initial, case.conditions)
        self.sphere = (self.problem.body_id == 2).nonzero(as_tuple=True)[0]
        self.world, _ = build_contact_edges(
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
        self.offset = commands.cpu().tolist() if arm == "output" and gate else [0.] * len(self.conditions)
        self.finger_roles = self.problem.body_id < 2
        self.finger_index = self.problem.body_id.clamp(max=1)

    def predict(self, model, norm, index):
        context = self.conditioning[index]
        for stage in (model.input_norm, *model.node_norms):
            stage.lift_inputs = context
        condition = replace(self.conditions[index], graph_features=self.raw[index],
                            dt=self.durations[index])
        graph = self.graphs[index].expand(len(self.node), -1)
        output, pose = model(self.node, self.problem.mesh_edges, graph, self.world, self.reference)
        sphere, rotation = _sphere_residual_step(
            self.problem, self.initial, condition, pose, self.scale, self.sphere
        )
        if self.offset[index]:
            sphere = sphere + sphere.new_tensor([self.offset[index], 0., 0.])
        finger_delta = self.delta[index][self.finger_index] * self.finger_roles[:, None]
        point = self.initial.q + condition.dt * self.initial.velocity + output * self.scale + finger_delta
        point.index_copy_(0, self.sphere, sphere)
        point = torch.where(condition.fixed_mask, self.problem.X + condition.prescribed_u, point)
        return replace(self.initial, q=point, object_rotation=rotation,
                       velocity=(point - self.initial.q) / condition.dt)


def load_cases(split, device):
    if split not in ("train", "validation"):
        raise ValueError(split)
    cases, audit = load_partition(SPLITS, split, device)
    return cases, audit


def make_queries(cases, arm, norm):
    table = pi_table()
    return {cid: MatchedQueries(case, table[cid], arm, norm) for cid, case in cases.items()}


def checked_config(seed):
    _, _, payload = load(parent_checkpoint(), "cpu")
    return dict(payload["resolved_config"], sofa_adapter_version=2, seed=seed,
                output_contract="matched_lift_film_v1", train_ids=SPLITS["train_ids"],
                updates=MAXIMUM, checkpoint_updates=[0, INITIAL, MAXIMUM])


@torch.no_grad()
def check_pair(model, norm, cases):
    table = pi_table()
    result = {}
    for gate in (0, 1):
        cid = next(cid for cid in cases if table[cid]["gate"] == gate)
        case = cases[cid]
        plain = MatchedQueries(case, table[cid], "input", norm)
        output = MatchedQueries(case, table[cid], "output", norm)
        legacy = FingerPriorQueries(case.problem, case.initial, case.conditions, gate)
        max_reference_error = 0.
        for index in (0, 249, 449, 649):
            left = plain.predict(model, norm, index)
            right = output.predict(model, norm, index)
            legacy_right = legacy.predict(model, norm, index)
            expected = torch.zeros_like(right.q)
            expected[output.sphere, 0] = gate * legacy.lift(index)
            assert torch.allclose(right.q - left.q, expected, atol=1e-7, rtol=0)
            assert torch.equal(left.object_rotation, right.object_rotation)
            assert torch.equal(right.object_rotation, legacy_right.object_rotation)
            assert boundary_error(output, right.q, index) == boundary_error(plain, left.q, index) == 0.
            max_reference_error = max(max_reference_error, float((right.q - legacy_right.q).abs().max()))
        assert max_reference_error <= 1e-7, max_reference_error
        result[cid] = dict(gate=gate, max_reference_error_m=max_reference_error)
    return result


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
        criteria = read(folder / "source_metadata" / "common_config.json")["classification_criteria"]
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


def run_folder(arm, seed):
    return OUT / f"{arm}_s{seed}"


def train(arm, seed, update):
    folder = run_folder(arm, seed)
    start_update = 0 if update == INITIAL else INITIAL
    trace = folder / f"training_{update:06d}.jsonl"
    if trace.exists():
        raise FileExistsError(trace)
    cases, audit = load_cases("train", "cuda:0")
    if not start_update:
        folder.mkdir(exist_ok=False)
        norm, stats = normalization_from_train(list(cases.values()))
        norm = norm.to("cuda:0")
        config = checked_config(seed)
        model = model_for(config, norm)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        checks = check_pair(model, norm, cases)
        write(folder / "setup.json", dict(seed=seed, arm=arm, initial_digest=parameter_digest(model),
              protocol_sha256=file_hash(OUT / "protocol.json"), input_audit=audit, normalization=stats,
              run_code_sha256=file_hash(Path(__file__)), references=checks,
              gpu=os.environ["CUDA_VISIBLE_DEVICES"], config=config))
        freeze(folder, model, norm, config, optimizer, 0, 0.)
    else:
        model, norm, payload, _ = restore(folder, start_update, "cuda:0")
        config = payload["resolved_config"]
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        optimizer.load_state_dict(payload["optimizer_state"])
        assert {int(state["step"]) for state in optimizer.state.values()} == {start_update}
        assert read(folder / "setup.json")["run_code_sha256"] == file_hash(Path(__file__))
    queries = make_queries(cases, arm, norm)
    plan = schedule(dict(SPLITS, seed=seed, updates=INITIAL))
    if seed == 11:
        assert plan == read(DIRECT / "training_plan.json")["rows"]
    begin = perf_counter()
    model.train()
    with trace.open("x", encoding="utf8", buffering=1) as stream:
        for step in range(start_update + 1, update + 1):
            row = plan[(step - 1) % INITIAL]
            cid, index = row["case"], row["query"]
            optimizer.zero_grad(set_to_none=True)
            point = queries[cid].predict(model, norm, index)
            loss, values = loss_for_endpoint(point, cases[cid], norm, index, config)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["gradient_clip"], error_if_nonfinite=True
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} {seed} {step}: nonfinite loss")
            optimizer.step()
            stream.write(json.dumps(dict(update=step, **row, loss=float(loss.detach()),
                                         position=float(values["base_position_loss"]), grad=float(gradient)),
                                    allow_nan=False) + "\n")
            if step % 100 == 0:
                print(arm, seed, step, f"{perf_counter()-begin:.1f}s", flush=True)
    assert len(optimizer.state) == sum(1 for _ in model.parameters())
    assert {int(state["step"]) for state in optimizer.state.values()} == {update}
    freeze(folder, model, norm, config, optimizer, update, perf_counter()-begin)
    fit = train_hold(model, queries, norm)
    write(folder / f"train_fit_{update:06d}.json", fit)
    print(arm, seed, update, "TRAIN", fit["matches"], fit["hold_height_mae_mm"], flush=True)


@torch.no_grad()
def replay(arm, seed):
    decision = read(OUT / "budget_decision.json")
    update = 0 if arm == "prior" else decision["selected"]
    folder = run_folder("output" if arm == "prior" else arm, seed)
    model, norm, _, seal = restore(folder, update, "cuda:0")
    model.eval().requires_grad_(False)
    cases, audit = load_cases("validation", "cuda:0")
    queries = make_queries(cases, "output" if arm == "prior" else arm, norm)
    dest = folder / "validation" / f"update_{update:06d}"
    for cid, query in queries.items():
        case_folder = dest / cid
        if (case_folder / "rollout.json").exists():
            continue
        case_folder.mkdir(parents=True, exist_ok=True)
        stats = save_query_trajectory(case_folder, query, model, norm, seal, cid)
        print(arm, seed, update, cid, f"{stats['loop_seconds']:.1f}s", flush=True)
    if not (dest / "verified_inputs.json").exists():
        write(dest / "verified_inputs.json", audit)


def decide():
    rows = {}
    for seed in SETUP["seeds"]:
        metadata = [read(run_folder(arm, seed) / "setup.json") for arm in ARMS]
        assert metadata[0]["initial_digest"] == metadata[1]["initial_digest"]
        assert metadata[0]["protocol_sha256"] == metadata[1]["protocol_sha256"] == file_hash(OUT / "protocol.json")
        assert metadata[0]["run_code_sha256"] == metadata[1]["run_code_sha256"] == file_hash(Path(__file__))
        assert metadata[0]["config"] == metadata[1]["config"]
        traces = [[(r["case"], r["query"]) for r in map(json.loads, (run_folder(arm, seed)
                   / f"training_{INITIAL:06d}.jsonl").read_text().splitlines())] for arm in ARMS]
        assert len(traces[0]) == INITIAL and traces[0] == traces[1]
        for arm in ARMS:
            fit = read(run_folder(arm, seed) / f"train_fit_{INITIAL:06d}.json")
            rows[f"{arm}_s{seed}"] = {k: v for k, v in fit.items() if k != "rows"}
    extend = any(not rows[f"input_s{seed}"]["fit_screen_pass"] for seed in SETUP["seeds"])
    write(OUT / "budget_decision.json", dict(selected=MAXIMUM if extend else INITIAL, initial_train_fit=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "decide", "replay"))
    parser.add_argument("--arm", choices=(*ARMS, "prior"))
    parser.add_argument("--seed", type=int, choices=SETUP["seeds"], default=11)
    parser.add_argument("--update", type=int, choices=(INITIAL, MAXIMUM), default=INITIAL)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if args.command == "decide":
            decide()
        else:
            assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            assert torch.cuda.device_count() == 1
            if args.command == "train":
                assert args.arm in ARMS
                train(args.arm, args.seed, args.update)
            else:
                replay(args.arm, args.seed)
