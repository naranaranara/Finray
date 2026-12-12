"""GRIP GNN: deformable fingers, mean translation and spatial rotation.

The default path retains the original parameters and arithmetic.
"""
from copy import deepcopy
import math
import torch
from pgr.models.baseline import GNN, SimpleMLP
from pgr.data.grip import NODE_DIM, EDGE_DIM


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


class GripGNN(GNN):
    def __init__(self, architecture, output_init_gain=.1,
                 pose_init_gain=.01):
        if not math.isfinite(pose_init_gain) or not 0 < pose_init_gain <= 1:
            raise ValueError('Positive finite pose initialization gain required')
        if not math.isfinite(output_init_gain) or not 0 < output_init_gain <= 1:
            raise ValueError('GRIP output initialization gain must be in (0,1]')
        super().__init__(architecture)
        width = architecture[2]
        self.input_norm = torch.nn.LayerNorm(width)
        self.node_norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(width) for _ in self.processors])
        with torch.no_grad():
            for decoder in self.decoders:
                decoder.lin_last.weight.mul_(output_init_gain)
                decoder.lin_last.bias.zero_()
        self.encode_reference_node = SimpleMLP(NODE_DIM, width, 1, width)
        self.encode_reference_edge = SimpleMLP(EDGE_DIM, width, 1, width)
        self.condition_projections = torch.nn.ModuleList(
            [torch.nn.Linear(width, width) for _ in range(len(self.processors) + 1)])
        with torch.no_grad():
            for layer in [self.encode_reference_node.lin_last,
                          self.encode_reference_edge.lin_last, *self.condition_projections]:
                layer.weight.mul_(.1)
                layer.bias.zero_()
        self.object_pose = SimpleMLP(width, width, 1, 6)
        with torch.no_grad():
            self.object_pose.lin_last.weight.mul_(pose_init_gain)
            self.object_pose.lin_last.bias.zero_()
        self.pool_projection = torch.nn.Linear(11*width+2, width, bias=False)
        torch.nn.init.zeros_(self.pool_projection.weight)
        self.force_processors = torch.nn.ModuleList()
        self.force_norms = torch.nn.ModuleList()
        self.force_projections = torch.nn.ModuleList()

    def split_force_tail(self):
        """Clone two blocks after restoring the matched initialization."""
        if self.force_processors or len(self.processors) != 6:
            raise ValueError("The 4+2 split requires an unsplit six-block network")
        self.force_processors = deepcopy(self.processors[-2:])
        self.force_norms = deepcopy(self.node_norms[-2:])
        self.force_projections = deepcopy(self.condition_projections[-2:])
        self.model_config["split_tail"] = True

    @staticmethod
    def _block(state, graph, edge_index, world, processor, norm, projection):
        h, mesh_ij, mesh_ji, world_ij, world_ji = state
        delta, mesh_ij, mesh_ji, world_ij, world_ji = processor(
            x=h + projection(graph), edge_index=edge_index, edge_feature_ji=mesh_ji,
            edge_feature_ij=mesh_ij, edge_index_WrldSp=world,
            edge_feature_ji_WrldSp=world_ji, edge_feature_ij_WrldSp=world_ij)
        return norm(h + delta), mesh_ij, mesh_ji, world_ij, world_ji

    def forward(self, x, edge_index, graph_level, world, reference):
        mesh_ji, mesh_ij = reference['fixed_mesh_inputs']
        mesh_ji = self.encode_edge(mesh_ji)
        mesh_ij = self.encode_edge(mesh_ij)
        mesh_ji = mesh_ji + self.encode_reference_edge(reference['mesh_ji'])
        mesh_ij = mesh_ij + self.encode_reference_edge(reference['mesh_ij'])
        relative = x[world[0], :3] - x[world[1], :3]
        distance = torch.linalg.vector_norm(relative, dim=1, keepdim=True)
        world_ji = self.encode_edge_WS(torch.cat((relative, distance), 1))
        world_ij = self.encode_edge_WS(torch.cat((-relative, distance), 1))
        h = self.encode_nodal(x)
        graph = self.encode_graph_level(graph_level)
        h = h + self.encode_reference_node(reference['node'])
        h = h + self.condition_projections[0](graph)
        h = self.input_norm(h)
        state = h, mesh_ij, mesh_ji, world_ij, world_ji
        fork = len(self.processors) - len(self.force_processors)
        for i, (processor, norm) in enumerate(zip(self.processors, self.node_norms)):
            if i == fork:
                # Share both node and edge features up to the branch point.
                force_state = state
            state = self._block(state, graph, edge_index, world, processor, norm,
                                self.condition_projections[i+1])
        h = state[0] * graph
        force_h = h
        if self.force_processors:
            for block in zip(self.force_processors, self.force_norms, self.force_projections):
                force_state = self._block(force_state, graph, edge_index, world, *block)
            force_h = force_state[0] * graph
        output = torch.cat([decoder(force_h) for decoder in self.decoders], 1)
        mask = reference['fixed_object_pool'][0]
        pose = self.read_object_pose(h, reference, mask)
        return output, pose

    def pool_object(self, h, reference, mask):
        context = spatial_contact_features(h, reference, mask)
        return h[mask].mean(0, keepdim=True) + self.pool_projection(context)

    def read_object_pose(self, h, reference, mask):
        mean = h[mask].mean(0, keepdim=True)
        spatial = self.pool_object(h, reference, mask)
        translation = self.object_pose(mean)[0, :3]
        rotation = self.object_pose(spatial)[0, 3:]
        return torch.cat((translation, rotation))
