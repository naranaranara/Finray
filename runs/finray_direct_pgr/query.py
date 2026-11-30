"""Direct time queries using the existing SOFA v2 GNN and rigid readout."""

from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pgr.inference_sofa import predict_step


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

    def predict(self, model, norm, index):
        if model.model_config.get("sofa_adapter_version") != 2:
            raise ValueError("Direct query checkpoints require SOFA adapter v2")
        return predict_step(model, self.problem, self.initial, self.condition(index), norm)

    def __len__(self):
        return len(self.conditions)
