"""GRIP GNN: deformable fingers, mean translation and spatial rotation.

Parameter names/order and the original GNN arithmetic are unchanged.
"""
import math
import torch
from torch.utils.checkpoint import checkpoint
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


def spatial_contact_features(h, x, world, reference, mask):
    obj = h[mask]
    fixed_pool = reference.get('fixed_object_pool')
    if fixed_pool is None:
        offset, support = spatial_pool_geometry(x, world, reference, mask, h.dtype)
    else:
        _, offset, support = fixed_pool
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
    def __init__(self, architecture, normalization, output_init_gain=.1,
                 pose_init_gain=.01):
        if not math.isfinite(pose_init_gain) or not 0 < pose_init_gain <= 1:
            raise ValueError('Positive finite pose initialization gain required')
        if not math.isfinite(output_init_gain) or not 0 < output_init_gain <= 1:
            raise ValueError('GRIP output initialization gain must be in (0,1]')
        super().__init__(architecture, normalization, 0.)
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
        # Execution-only choice: no parameters, checkpoint schema or math changes.
        self.checkpoint_processors = True
        # Opt-in E experiment; no extra parameters or change to initialization.
        self.spatial_translation = False
        self.early_film = None
        self.rigid_decoder_conditioned = False
        self.world_gap_conditioned = False
        self.world_gap_local = False
        self.world_face_kinematics = False

    def forward(self, x, edge_index, graph_level, world, reference):
        fixed_mesh = reference.get('fixed_mesh_inputs')
        mesh_ji, mesh_ij = mesh_geometry(x, edge_index) if fixed_mesh is None else fixed_mesh
        mesh_ji = self.encode_edge(mesh_ji)
        mesh_ij = self.encode_edge(mesh_ij)
        mesh_ji = mesh_ji + self.encode_reference_edge(reference['mesh_ji'])
        mesh_ij = mesh_ij + self.encode_reference_edge(reference['mesh_ij'])
        relative = x[world[0], :3] - x[world[1], :3]
        distance = torch.linalg.vector_norm(relative, dim=1, keepdim=True)
        world_context = distance
        if self.world_gap_conditioned or self.world_face_kinematics:
            role = reference['node'][:, :3].argmax(1)
            a, b = role[world[0]], role[world[1]]
            sphere_edge = (a == 2) ^ (b == 2)
            if self.world_face_kinematics:
                finger = torch.where(a == 2, world[1], world[0])
                features = reference['world_face_kinematics'][finger]
            elif self.world_gap_local:
                finger = torch.where(a == 2, world[1], world[0])
                features = reference['world_nominal_gaps'][finger, None]
            else:
                finger = torch.minimum(a, b).clamp_max(1)
                features = reference['world_nominal_gaps'][finger, None]
            # The nominal clearance belongs to the pair, independent of direction.
            features = torch.where(sphere_edge[:, None], features, 0.)
            world_context = torch.cat((distance, features), 1)
        world_ji = self.encode_edge_WS(torch.cat((relative, world_context), 1))
        world_ij = self.encode_edge_WS(torch.cat((-relative, world_context), 1))
        h = self.encode_nodal(x)
        graph = self.encode_graph_level(graph_level)
        h = h + self.encode_reference_node(reference['node'])
        if 'contact_physics' in reference:
            h = h + self.encode_physics(reference['contact_physics'])
        h = h + self.condition_projections[0](graph)
        h = self.input_norm(h)
        for i, (processor, norm) in enumerate(zip(self.processors, self.node_norms)):
            previous = h
            conditioned = h + self.condition_projections[i+1](graph)
            if i == 0 and self.early_film is not None:
                # These normalized graph channels are shared by all nodes.
                # Time, commanded left/right closing z, sphere radius and mass.
                scale, shift = self.early_film(graph_level[:1, (1, 11, 14, 18, 19)]).chunk(2, dim=1)
                conditioned = conditioned * (1. + scale) + shift
            process = processor
            if self.checkpoint_processors and torch.is_grad_enabled():
                # Bind the module itself (not a loop-variable closure) for backward.
                def process(*args, _processor=processor, **kwargs):
                    return checkpoint(_processor, *args, use_reentrant=False, **kwargs)
            h, mesh_ij, mesh_ji, world_ij, world_ji = process(
                x=conditioned, edge_index=edge_index, edge_feature_ji=mesh_ji,
                edge_feature_ij=mesh_ij, edge_index_WrldSp=world,
                edge_feature_ji_WrldSp=world_ji, edge_feature_ij_WrldSp=world_ij)
            h = norm(previous + h)
        h = h * graph
        output = torch.cat([decoder(h) for decoder in self.decoders], 1)
        fixed_pool = reference.get('fixed_object_pool')
        if fixed_pool is None:
            mask = reference['node'][:, 2] == 1
            if int(mask.sum()) < 3:
                raise ValueError('Rigid bottle requires at least three reference nodes')
        else:
            mask = fixed_pool[0]
        pose = self.read_object_pose(h, x, world, reference, mask)
        return output, pose

    def pool_object(self, h, x, world, reference, mask):
        context = spatial_contact_features(h, x, world, reference, mask)
        return h[mask].mean(0, keepdim=True) + self.pool_projection(context)

    def read_object_pose(self, h, x, world, reference, mask):
        mean = h[mask].mean(0, keepdim=True)
        spatial = self.pool_object(h, x, world, reference, mask)
        linear = spatial if self.spatial_translation else mean
        if self.rigid_decoder_conditioned:
            context = reference["rigid_decoder_condition"].reshape(1, 3)
            linear = torch.cat((linear, context), dim=1)
            spatial = torch.cat((spatial, context), dim=1)
        translation = self.object_pose(linear)[0, :3]
        rotation = self.object_pose(spatial)[0, 3:]
        return torch.cat((translation, rotation))
