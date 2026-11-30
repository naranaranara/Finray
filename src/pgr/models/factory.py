"""Build GRIP and SOFA models from their saved configurations."""
import math

import torch

from pgr.models.grip import GripGNN


def architecture(graph_dim=23, width=32, rounds=6):
    hidden = 2 * width
    return (
        6,
        4,
        width,
        width,
        hidden,
        3,
        hidden,
        3,
        hidden,
        3,
        hidden,
        3,
        rounds,
        hidden,
        2,
        3,
        graph_dim,
        width,
        width,
        hidden,
        2,
        4,
        width,
        hidden,
        3,
        hidden,
        3,
        width,
    )


def _surface_model(config, normalization):
    network = architecture(23, config.get('width', 32), config.get('rounds', 6))
    model = GripGNN(network, normalization.values, config.get('output_init_gain', .1),
                    config.get('pose_init_gain', .01))
    model.output_mode = 'incremental'
    model.reference_center = config['kind'] == 'grip_se3_reference_center'
    model.spatial_translation = config['object_pooling'] == 'spatial_pose_v1'
    model.input_schema = config['input_schema']
    model.world_policy = 'spatial_multibody_v1'
    model.model_config = dict(config)
    return model


def create_model(config, normalization):
    if config.get('kind') == 'finray_sofa_se3_increment':
        return create_sofa_model(config, normalization)
    if config.get('kind') not in ('grip_se3_increment', 'grip_se3_reference_center'):
        raise ValueError('Retired GRIP/other model; unsupported model kind')
    if (config.get('input_schema') != 'contact_prediction_v1'
            or normalization.input_schema != 'contact_prediction_v1'
            or config.get('graph_dim') != 23
            or config.get('world_policy') != 'spatial_multibody_v1'
            or config.get('object_pooling') not in ('split_spatial_contact_v1', 'spatial_pose_v1')
            or (config.get('object_pooling') == 'spatial_pose_v1'
                and config.get('kind') != 'grip_se3_increment')
            or config.get('output_mode', 'incremental') != 'incremental'
            or config.get('grip_frame_output_version') != 1
            or config.get('grip_se3_version') != 1
            or config.get('rotation_state_version') != 1
            or config.get('coordinate_frame') != 'hand'
            or config.get('velocity_correction') is not False
            or config.get('use_reference_roles') is not True
            or config.get('processor_conditioning') is not True
            or config.get('zero_output_init', False)):
        raise ValueError('Final GRIP requires split pooling, graph23, hand/direct, reference roles and version1')
    model = _surface_model(config, normalization)
    model.TotalParameters, model.TotalTrainableParameters = model.CountNumberOfTrainableParameters()
    return model


def zero_extend_input(original, channels):
    replacement = torch.nn.Linear(original.in_features + channels, original.out_features)
    with torch.no_grad():
        replacement.weight[:, :original.in_features].copy_(original.weight)
        replacement.weight[:, original.in_features:].zero_()
        replacement.bias.copy_(original.bias)
    return replacement


def create_sofa_model(config, normalization):
    from pgr.data.sofa import SCHEMA

    if (config.get('kind') != 'finray_sofa_se3_increment'
            or config.get('input_schema') != SCHEMA or normalization.input_schema != SCHEMA
            or config.get('graph_dim') != 23 or config.get('coordinate_frame') != 'world'
            or config.get('world_policy') != 'spatial_multibody_v1'
            or config.get('object_pooling') != 'split_spatial_contact_v1'
            or config.get('output_mode') != 'incremental'
            or config.get('sofa_adapter_version') not in (1, 2, 3)):
        raise ValueError('Unsupported SOFA model/input contract')
    model = _surface_model(config, normalization)
    early_film = config.get('sofa_early_film', False)
    rigid_condition = config.get('sofa_rigid_decoder_condition', False)
    world_gap = config.get('sofa_world_gap_condition', False)
    local_gap = config.get('sofa_world_local_gap_condition', False)
    face_kinematics = config.get('sofa_world_face_kinematics', False)
    if not isinstance(early_film, bool) or (early_film and config['sofa_adapter_version'] != 2):
        raise ValueError('Early FiLM is available only for SOFA adapter v2')
    if not isinstance(rigid_condition, bool) or (rigid_condition and (early_film or config['sofa_adapter_version'] != 2)):
        raise ValueError('Rigid Decoder conditions require SOFA adapter v2 without FiLM')
    if (not isinstance(world_gap, bool) or not isinstance(local_gap, bool) or (world_gap and local_gap)
            or ((world_gap or local_gap) and (rigid_condition or early_film or config['sofa_adapter_version'] != 2))):
        raise ValueError('World-edge gaps require SOFA adapter v2 without other condition adapters')
    if not isinstance(face_kinematics, bool) or (face_kinematics and (early_film or rigid_condition or world_gap
            or local_gap or config['sofa_adapter_version'] != 2)):
        raise ValueError('Face gap kinematics require SOFA adapter v2 without other condition adapters')
    if early_film:
        width = config.get('width', 32)
        model.early_film = torch.nn.Sequential(torch.nn.Linear(5, width), torch.nn.SiLU(),
                                               torch.nn.Linear(width, 2 * width))
        torch.nn.init.zeros_(model.early_film[-1].weight)
        torch.nn.init.zeros_(model.early_film[-1].bias)
    if rigid_condition:
        model.object_pose.lin_first = zero_extend_input(model.object_pose.lin_first, 3)
        model.rigid_decoder_conditioned = True
    if world_gap or local_gap:
        model.encode_edge_WS.lin_first = zero_extend_input(model.encode_edge_WS.lin_first, 1)
        model.world_gap_conditioned = True
        model.world_gap_local = local_gap
    if face_kinematics:
        model.encode_edge_WS.lin_first = zero_extend_input(model.encode_edge_WS.lin_first, 2)
        model.world_face_kinematics = True
    if config['sofa_adapter_version'] == 3:
        scales = config.get('residual_scales', ())
        if len(scales) != 3 or not all(math.isfinite(s) and s > 0 for s in scales):
            raise ValueError('Expected positive finger, center and rotation residual scales')
        width = config.get('width', 32)
        model.encode_physics = torch.nn.Sequential(torch.nn.Linear(21, width), torch.nn.SiLU(),
                                                   torch.nn.Linear(width, width))
        torch.nn.init.zeros_(model.encode_physics[-1].weight)
        torch.nn.init.zeros_(model.encode_physics[-1].bias)
    if config['sofa_adapter_version'] in (2, 3):
        # A fresh model starts at exactly the kinematic baseline.
        for head in [*model.decoders, model.object_pose]:
            head.lin_last.weight.detach().zero_()
            head.lin_last.bias.detach().zero_()
    model.TotalParameters, model.TotalTrainableParameters = model.CountNumberOfTrainableParameters()
    return model
