"""Build the Fin Ray SOFA graph network."""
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


def create_sofa_model(config, normalization):
    from pgr.data.sofa import SCHEMA

    if (config.get('kind') != 'finray_sofa_se3_increment'
            or config.get('input_schema') != SCHEMA or normalization.input_schema != SCHEMA
            or config.get('graph_dim') != 23 or config.get('coordinate_frame') != 'world'
            or config.get('world_policy') != 'spatial_multibody_v1'
            or config.get('object_pooling') != 'split_spatial_contact_v1'
            or config.get('output_mode') != 'incremental'
            or config.get('sofa_adapter_version') != 2):
        raise ValueError('Unsupported SOFA model/input contract')
    network = architecture(23, config['width'], config['rounds'])
    model = GripGNN(network, config['output_init_gain'], config['pose_init_gain'])
    model.input_schema = config['input_schema']
    model.output_mode = 'incremental'
    model.model_config = dict(config)
    for head in [*model.decoders, model.object_pose]:
        head.lin_last.weight.detach().zero_()
        head.lin_last.bias.detach().zero_()
    return model
