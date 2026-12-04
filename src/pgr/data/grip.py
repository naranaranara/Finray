"""Frozen contact supervision for the Fin Ray position loss."""
from time import perf_counter

NODE_DIM = 9
EDGE_DIM = 5


def ensure_reference(trajectory, step):
    if trajectory.references[step] is None:
        from pgr.geometry.grip import reference_cache
        begin=perf_counter()
        trajectory.references[step] = reference_cache(trajectory.problem,trajectory.states[step])
        trajectory.metadata['reference_cache_build_s']=trajectory.metadata.get('reference_cache_build_s',0.)+perf_counter()-begin
        trajectory.metadata['reference_cache_build_count']=trajectory.metadata.get('reference_cache_build_count',0)+1
    return trajectory.references[step]
