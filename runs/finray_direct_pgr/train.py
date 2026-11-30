"""Train one prespecified direct-query PGR with the existing PGR loss."""

from pathlib import Path
from time import perf_counter
import json
import os
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "finray_pgr_relative_motion_pilot"))
from train_ab import DATA, ensure_reference, file_hash, load, load_case, parent_checkpoint
from train_ab import read, read_manifest, save, verify_files, write
from pgr.losses.pgr import pair_relative_prg_loss
from pgr.training.checkpoint import parameter_digest
from pgr.training.sofa import initialize
from query import DirectQueries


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
    if split == "validation":
        assert ids == manifest["split"][split]
    else:
        assert len(ids) == 14 and set(ids) <= set(manifest["split"][split])
    assert not set(settings["train_ids"]) & set(settings["validation_ids"])
    records = {r["condition_id"]: r for r in manifest["cases"]}
    audit = verify_files(DATA, manifest, ids)
    return {cid: load_case(DATA, records[cid], device, cache_references_on_cpu=split=="train")
            for cid in ids}, audit


def boundary_error(queries, point, index):
    condition = queries.condition(index)
    exact = queries.problem.X + condition.prescribed_u
    return float((point[condition.fixed_mask] - exact[condition.fixed_mask]).abs().max())


@torch.no_grad()
def verify_query(queries, model, norm):
    model.eval()
    index = 512
    start = queries.initial
    prediction = queries.predict(model, norm, index)
    _ = queries.predict(model, norm, 74)
    repeated = queries.predict(model, norm, index)
    diff = float((prediction.q - repeated.q).abs().max())
    rotation_diff = float((prediction.object_rotation - repeated.object_rotation).abs().max())
    assert diff <= 1e-7 and rotation_diff <= 1e-9
    condition = queries.condition(index)
    assert condition.dt > 5 and float(condition.graph_features[0]) == 0.
    assert boundary_error(queries, prediction.q, index) == 0.
    free = ~condition.fixed_mask & (queries.problem.body_id != 2)[:, None]
    extrapolated = start.q + condition.dt * start.velocity
    assert torch.equal(prediction.q[free], extrapolated[free])
    return dict(query_order_max_node_difference_m=diff, query_order_max_rotation_difference=rotation_diff,
                exact_finger_extrapolation_at_initialization=True, boundary_error_m=0.)


def loss_for_endpoint(prediction, trajectory, norm, index, config):
    ref = ensure_reference(trajectory, index)
    target = trajectory.targets[index]
    loss, detail = pair_relative_prg_loss(
        pred_position=prediction.q, target_position=target.next_q, current_position=ref.anchor_q,
        position_std=norm.values[1][:3], node_mask=target.node_mask,
        pair_opponent_offset=ref.opponent_offset, pair_weight=ref.weight, pair_gap=ref.gap,
        pair_normal=ref.normal, pair_active_radius=ref.active_radius, pair_valid=ref.valid,
        lambda_prg=config["lambda_prg"], closing_weight=config["closing_weight"],
    )
    return config["lambda_position"] * loss, detail


def run():
    assert "GPU-" in os.environ["CUDA_VISIBLE_DEVICES"] and torch.cuda.device_count() == 1
    if (OUT / "training.jsonl").exists():
        raise FileExistsError("Preserve the existing optimization log")
    settings = read(OUT / "protocol.json")
    parent = parent_checkpoint()
    old_model, norm, payload = load(parent, "cuda:0")
    config = dict(payload["resolved_config"], sofa_adapter_version=2, seed=settings["seed"],
                  updates=settings["updates"], output_contract="frame_zero_time_query_v1",
                  checkpoint_updates=settings["checkpoint_updates"])
    assert config["train_ids"] == settings["train_ids"]
    del old_model, payload
    model = initialize(config, norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    rows = schedule(settings)
    cases, audit = load_partition(settings, "train", "cuda:0")
    queries = {cid: DirectQueries(t.problem, t.initial, t.conditions) for cid, t in cases.items()}
    query_audit = verify_query(queries[settings["train_ids"][0]], model, norm)
    write(OUT / "training_plan.json", dict(rows=rows, protocol_sha256=file_hash(OUT/"protocol.json"),
        source_normalization_checkpoint_sha256=file_hash(parent), initial_digest=parameter_digest(model),
        verify_query=query_audit, input_audit=audit))
    start = perf_counter()
    model.train()
    with (OUT / "training.jsonl").open("x", encoding="utf8", buffering=1) as stream:
        for update, row in enumerate(rows, 1):
            cid, index = row["case"], row["query"]
            optimizer.zero_grad(set_to_none=True)
            prediction = queries[cid].predict(model, norm, index)
            loss, metrics = loss_for_endpoint(prediction, cases[cid], norm, index, config)
            assert torch.isfinite(loss) and torch.isfinite(prediction.q).all()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            stream.write(json.dumps(dict(update=update, **row, loss=float(loss.detach()), grad=float(grad),
                active_pair_fraction=float(metrics["active_pair_fraction"])), allow_nan=False) + "\n")
            if update % 100 == 0:
                print(update, float(loss.detach()), round(perf_counter() - start, 2), flush=True)
            if update in settings["checkpoint_updates"]:
                assert {int(x["step"]) for x in optimizer.state.values()} == {update}
                path = OUT / f"update_{update:06d}.pt"
                save(path, model, norm, config, optimizer, update)
                write(path.with_suffix(".json"), dict(update=update, checkpoint_sha256=file_hash(path),
                                                      seconds=perf_counter()-start))
    write(OUT / "training_done.json", dict(updates=settings["updates"], seconds=perf_counter()-start))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        run()
