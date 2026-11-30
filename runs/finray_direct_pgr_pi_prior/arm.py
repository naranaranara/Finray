"""Pi-prior (P) and Pi-input (I) arms on top of the unchanged direct-query PGR."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
DIRECT = RUNS / "finray_direct_pgr"
sys.path.insert(0, str(DIRECT))
from query import DirectQueries  # noqa: E402
from pgr.models.factory import create_model  # noqa: E402

PI_SHA256 = "720a69b51af2524de3dc378623b575c30301c8701dac17c030d62e3868ae29be"
ARMS = ("P", "I", "F")


def pi_table():
    path = OUT / "pi_values.json"
    assert sha256(path.read_bytes()).hexdigest() == PI_SHA256
    return {row["case"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}


class PriorQueries(DirectQueries):
    """Sphere translated up by gate * planned lift; everything else unchanged."""

    def __init__(self, problem, initial, conditions, gate):
        super().__init__(problem, initial, conditions)
        self.gate = float(gate)
        self.sphere = problem.body_id == 2
        origin = conditions[0].graph_features
        self.origin_lift = 0.5 * (float(origin[3]) + float(origin[6]))

    def lift(self, index):
        endpoint = self.conditions[index].graph_features
        return 0.5 * (float(endpoint[9]) + float(endpoint[12])) - self.origin_lift

    def predict(self, model, norm, index):
        state = super().predict(model, norm, index)
        if not self.gate:
            return state
        q = state.q.clone()
        q[self.sphere, 0] = q[self.sphere, 0] + self.gate * self.lift(index)
        return replace(state, q=q)


class FingerPriorQueries(PriorQueries):
    """Arm P plus each finger's free DOFs translated by its planned base command change."""

    def __init__(self, problem, initial, conditions, gate):
        super().__init__(problem, initial, conditions, gate)
        self.sides = [(problem.body_id == side) for side in (0, 1)]
        self.finger_origin = conditions[0].graph_features[3:9].reshape(2, 3).clone()

    def finger_offset(self, index):
        endpoint = self.conditions[index].graph_features[9:15].reshape(2, 3)
        return endpoint - self.finger_origin

    def predict(self, model, norm, index):
        state = super().predict(model, norm, index)
        offset = torch.zeros_like(state.q)
        delta = self.finger_offset(index).to(state.q)
        for side, mask in enumerate(self.sides):
            offset[mask] = delta[side]
        fixed = self.conditions[index].fixed_mask
        return replace(state, q=torch.where(fixed, state.q, state.q + offset))


def make_queries(arm, cases):
    table = pi_table()
    queries = {}
    for cid, t in cases.items():
        row = table[cid]
        if arm == "P":
            queries[cid] = PriorQueries(t.problem, t.initial, t.conditions, row["gate"])
        elif arm == "F":
            queries[cid] = FingerPriorQueries(t.problem, t.initial, t.conditions, row["gate"])
        elif arm == "I":
            t.problem.contact_context["rigid_decoder_condition"] = t.initial.q.new_tensor([row["pi"] - 1.0, 0.0, 0.0])
            queries[cid] = DirectQueries(t.problem, t.initial, t.conditions)
        else:
            raise ValueError(arm)
    return queries


def initialize_arm(arm, config, norm):
    """Same settings as pgr.training.sofa.initialize; I adds the zero-initialized Decoder channels."""
    settings = dict(kind="finray_sofa_se3_increment", input_schema="finray_sofa_surface_v1",
                    graph_dim=23, width=config["width"], rounds=config["rounds"],
                    world_policy="spatial_multibody_v1", coordinate_frame="world",
                    output_mode="incremental", object_pooling="split_spatial_contact_v1",
                    output_init_gain=config["output_init_gain"], pose_init_gain=config["pose_init_gain"],
                    sofa_adapter_version=2)
    if arm == "I":
        settings["sofa_rigid_decoder_condition"] = True
    torch.manual_seed(config["seed"])
    return create_model(settings, norm).to(norm.values[0].device)
