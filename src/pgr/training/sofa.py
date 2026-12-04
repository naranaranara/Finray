"""Initialize the graph network with the frozen Fin Ray settings."""
import torch

from pgr.data.sofa import SCHEMA
from pgr.models.factory import create_sofa_model


def initialize(config, normalization):
    settings = dict(kind='finray_sofa_se3_increment', input_schema=SCHEMA,
                    graph_dim=23, width=config['width'], rounds=config['rounds'],
                    world_policy='spatial_multibody_v1', coordinate_frame='world',
                    output_mode='incremental', object_pooling='split_spatial_contact_v1',
                    output_init_gain=config['output_init_gain'], pose_init_gain=config['pose_init_gain'],
                    sofa_adapter_version=config.get('sofa_adapter_version', 2))
    torch.manual_seed(config['seed'])
    return create_sofa_model(settings, normalization).to(normalization.values[0].device)
