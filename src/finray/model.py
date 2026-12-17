"""Fin Ray GNN with separate mesh and world messages and a rigid pose head."""
import math

import torch
from torch import nn
from torch_geometric.utils import scatter

from finray.data.sofa import SCHEMA

NODE_DIM = 9
EDGE_DIM = 5


class SimpleMLP(nn.Module):
    def __init__(self, input_width, hidden_width, hidden_depth, output_width):
        super().__init__()
        self.hidden_depth = hidden_depth
        self.lin_first = nn.Linear(input_width, hidden_width, dtype=torch.float32)
        if hidden_depth > 1:
            self.lin_between = nn.ModuleList(
                [
                    nn.Linear(hidden_width, hidden_width, dtype=torch.float32)
                    for i in range(hidden_depth - 1)
                ]
            )
        self.lin_last = nn.Linear(hidden_width, output_width, dtype=torch.float32)
        self.ActFunc = nn.ReLU()

    def forward(self, x):
        x = self.lin_first(x)
        x = self.ActFunc(x)
        if self.hidden_depth > 1:
            for layer in self.lin_between:
                skip = x
                x = layer(x)
                x = torch.add(self.ActFunc(x), skip)
        x = self.lin_last(x)
        return x


class Processor(nn.Module):
    """Use the same antisymmetric message rule on mesh and world edges."""

    def __init__(self, width):
        super().__init__()
        # Module names and creation order are part of the released checkpoints.
        self.phiNN = SimpleMLP(3 * width, 2 * width, 3, width)
        self.phiNN_WldSp = SimpleMLP(3 * width, 2 * width, 3, width)
        self.gammaNN_New = SimpleMLP(3 * width, 2 * width, 3, width)

    @staticmethod
    def _messages(mlp, x, index, ij, ji):
        source, target = x[index[0]], x[index[1]]
        forward = mlp(torch.cat((source, target, ij), dim=1))
        reverse = mlp(torch.cat((target, source, ji), dim=1))
        return torch.add(reverse, forward, alpha=-1) * .5

    def forward(self, x, edges, mesh_ij, mesh_ji, world, world_ij, world_ji):
        mesh_msg = self._messages(self.phiNN, x, edges, mesh_ij, mesh_ji)
        world_msg = self._messages(self.phiNN_WldSp, x, world, world_ij, world_ji)
        mesh_sum = scatter(mesh_msg, edges[1], dim=0, dim_size=len(x), reduce="sum")
        world_sum = scatter(world_msg, world[1], dim=0, dim_size=len(x), reduce="sum")
        nodes = self.gammaNN_New(torch.cat((x, mesh_sum, world_sum), dim=1))
        return (nodes, mesh_ij + mesh_msg, mesh_ji - mesh_msg,
                world_ij + world_msg, world_ji - world_msg)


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


def spatial_pool_geometry(x, world, reference, mask, dtype):
    role = reference['node'][:, :3].argmax(1)
    fixed = reference['node'][mask, 3:6]
    radius = (fixed-fixed.mean(0)).square().sum(1).mean().sqrt()
    if not torch.isfinite(radius) or radius <= 0:
        raise ValueError('Positive finite fixed object radius required for pooling')
    current = x[mask, :3]
    offset = (current-current.mean(0)) / radius
    # Union of object endpoints: neither bidirectional nor duplicate edges
    # increase a node's weight. Empty neighborhoods have explicit zero occupancy.
    support = []
    for side in (0, 1):
        connected = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        for source, target in ((world[0], world[1]), (world[1], world[0])):
            eligible = mask[source] & (role[target] == side)
            connected[source[eligible]] = True
        weight = connected[mask].to(dtype)
        support.append((weight, weight.sum()))
    return offset, support


def spatial_contact_features(h, reference, mask):
    obj = h[mask]
    _, offset, support = reference['fixed_object_pool']
    moment = (offset.T @ obj / len(obj)).reshape(-1)
    parts = [moment]
    for weight, count in support:
        weighted = obj * weight[:, None]
        mean = weighted.sum(0) / count.clamp_min(1)
        spatial = (offset.T @ weighted / count.clamp_min(1)).reshape(-1)
        parts.extend((mean, spatial, (count / len(obj)).reshape(1)))
    return torch.cat(parts).unsqueeze(0)


def mesh_geometry(x, edge_index):
    relative = x[edge_index[0], :3] - x[edge_index[1], :3]
    distance = torch.linalg.vector_norm(relative, dim=1, keepdim=True)
    return torch.cat((relative, distance), 1), torch.cat((-relative, distance), 1)


class GripGNN(nn.Module):
    def __init__(self, width, rounds, output_init_gain, pose_init_gain):
        if not math.isfinite(pose_init_gain) or not 0 < pose_init_gain <= 1:
            raise ValueError('Positive finite pose initialization gain required')
        if not math.isfinite(output_init_gain) or not 0 < output_init_gain <= 1:
            raise ValueError('GRIP output initialization gain must be in (0,1]')
        super().__init__()
        hidden = 2 * width
        self.encode_nodal = SimpleMLP(6, hidden, 3, width)
        self.encode_edge = SimpleMLP(4, hidden, 3, width)
        self.encode_edge_WS = SimpleMLP(4, hidden, 3, width)
        self.encode_graph_level = SimpleMLP(23, hidden, 2, width)
        self.processors = nn.ModuleList(Processor(width) for _ in range(rounds))
        self.decoders = nn.ModuleList(SimpleMLP(width, hidden, 2, 1) for _ in range(3))
        self.input_norm = nn.LayerNorm(width)
        self.node_norms = nn.ModuleList(
            [nn.LayerNorm(width) for _ in self.processors])
        with torch.no_grad():
            for decoder in self.decoders:
                decoder.lin_last.weight.mul_(output_init_gain)
                decoder.lin_last.bias.zero_()
        self.encode_reference_node = SimpleMLP(NODE_DIM, width, 1, width)
        self.encode_reference_edge = SimpleMLP(EDGE_DIM, width, 1, width)
        self.condition_projections = nn.ModuleList(
            [nn.Linear(width, width) for _ in range(len(self.processors) + 1)])
        with torch.no_grad():
            for layer in [self.encode_reference_node.lin_last,
                          self.encode_reference_edge.lin_last, *self.condition_projections]:
                layer.weight.mul_(.1)
                layer.bias.zero_()
        self.object_pose = SimpleMLP(width, width, 1, 6)
        with torch.no_grad():
            self.object_pose.lin_last.weight.mul_(pose_init_gain)
            self.object_pose.lin_last.bias.zero_()
        self.pool_projection = nn.Linear(11*width+2, width, bias=False)
        nn.init.zeros_(self.pool_projection.weight)

    @staticmethod
    def _block(state, graph, edge_index, world, processor, norm, projection):
        h, mesh_ij, mesh_ji, world_ij, world_ji = state
        delta, mesh_ij, mesh_ji, world_ij, world_ji = processor(
            h + projection(graph), edge_index, mesh_ij, mesh_ji, world, world_ij, world_ji)
        return norm(h + delta), mesh_ij, mesh_ji, world_ij, world_ji

    def forward(self, x, edge_index, graph_level, world, reference):
        mesh_ji, mesh_ij = reference['fixed_mesh_inputs']
        mesh_ji = self.encode_edge(mesh_ji)
        mesh_ij = self.encode_edge(mesh_ij)
        mesh_ji = mesh_ji + self.encode_reference_edge(reference['mesh_ji'])
        mesh_ij = mesh_ij + self.encode_reference_edge(reference['mesh_ij'])
        world_ji, world_ij = mesh_geometry(x, world)
        world_ji = self.encode_edge_WS(world_ji)
        world_ij = self.encode_edge_WS(world_ij)
        h = self.encode_nodal(x)
        graph = self.encode_graph_level(graph_level)
        h = h + self.encode_reference_node(reference['node'])
        h = h + self.condition_projections[0](graph)
        h = self.input_norm(h)
        state = h, mesh_ij, mesh_ji, world_ij, world_ji
        for i, (processor, norm) in enumerate(zip(self.processors, self.node_norms)):
            state = self._block(state, graph, edge_index, world, processor, norm,
                                self.condition_projections[i+1])
        h = state[0] * graph
        output = torch.cat([decoder(h) for decoder in self.decoders], 1)
        mask = reference['fixed_object_pool'][0]
        pose = self.read_object_pose(h, reference, mask)
        return output, pose

    def read_object_pose(self, h, reference, mask):
        mean = h[mask].mean(0, keepdim=True)
        spatial = mean + self.pool_projection(spatial_contact_features(h, reference, mask))
        translation = self.object_pose(mean)[0, :3]
        rotation = self.object_pose(spatial)[0, 3:]
        return torch.cat((translation, rotation))


def initialize(config, normalization):
    settings = dict(kind='finray_sofa_se3_increment', input_schema=SCHEMA,
                    graph_dim=23, width=config['width'], rounds=config['rounds'],
                    world_policy='spatial_multibody_v1', coordinate_frame='world',
                    output_mode='incremental', object_pooling='split_spatial_contact_v1',
                    output_init_gain=config['output_init_gain'], pose_init_gain=config['pose_init_gain'],
                    sofa_adapter_version=config.get('sofa_adapter_version', 2))
    torch.manual_seed(config['seed'])
    return create_sofa_model(settings, normalization).to(normalization.values[0].device)


def create_sofa_model(config, normalization):
    if (config.get('kind') != 'finray_sofa_se3_increment'
            or config.get('input_schema') != SCHEMA or normalization.input_schema != SCHEMA
            or config.get('graph_dim') != 23 or config.get('coordinate_frame') != 'world'
            or config.get('world_policy') != 'spatial_multibody_v1'
            or config.get('object_pooling') != 'split_spatial_contact_v1'
            or config.get('output_mode') != 'incremental'
            or config.get('sofa_adapter_version') != 2):
        raise ValueError('Unsupported SOFA model/input contract')
    model = GripGNN(config['width'], config['rounds'], config['output_init_gain'], config['pose_init_gain'])
    model.input_schema = config['input_schema']
    model.output_mode = 'incremental'
    model.model_config = dict(config)
    for head in [*model.decoders, model.object_pose]:
        head.lin_last.weight.detach().zero_()
        head.lin_last.bias.detach().zero_()
    return model


def model_for(config, norm):
    model = initialize(config, norm)
    width = config["width"]
    model.input_norm = LiftFiLM(model.input_norm, width)
    model.node_norms = nn.ModuleList(LiftFiLM(norm_layer, width) for norm_layer in model.node_norms)
    model.to(norm.values[0].device)
    model.model_config["matched_lift_film"] = True
    return model
