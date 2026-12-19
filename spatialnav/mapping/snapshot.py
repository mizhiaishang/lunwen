import hashlib
import json
import math
from pathlib import Path

from .graph import RoomQueryIndex, identity


def load_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_source(path):
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def semantic_records(index, candidates_path, views_path):
    candidates, originals = load_file(candidates_path), load_file(views_path)
    by_room = {identity(row['room_id']): (offset, row) for offset, row in enumerate(originals)}
    if len(by_room) != len(originals) or len(candidates) != len(originals):
        raise ValueError('Semantic Room identities are not unique or aligned')
    evidence = {}
    for offset, candidate in enumerate(candidates):
        room = identity(candidate['room_id'])
        if room in evidence or room not in by_room:
            raise ValueError('Candidate Room identities do not match view records')
        original_offset, original = by_room[room]
        if candidate['scene'] != index.scene_id or original['scene'] != index.scene_id:
            raise ValueError('Semantic records belong to another scene')
        branch = candidate['fixed_view_conditional_verification']
        probabilities = branch.get('mean_log_probabilities')
        if probabilities is not None and (len(probabilities) != 3 or not all(map(math.isfinite, probabilities))):
            raise ValueError('Invalid A/B/C review scores')
        triggered = candidate['triggered']
        if triggered and probabilities is None:
            raise ValueError('Triggered review lacks scores')
        state = 'insufficient' if triggered and probabilities[2] >= max(probabilities[:2]) else (
            'reviewed_candidate' if triggered else 'candidates_agree')
        views = original['views']
        review_images = branch.get('images', [])
        if not set(review_images) <= {view['image'] for view in views}:
            raise ValueError('Review images are not in the original Room view pool')
        evidence[room] = dict(primary_type=branch['type'], centered_type=candidate['frame_centering_all_views_mean']['type'],
            voted_type=candidate['raw_all_views_vote']['type'], triggered=triggered, review_state=state,
            review_log_probabilities=probabilities, review_images=review_images, views=views,
            prediction_source=dict(file_source(candidates_path), pointer=f'/{offset}'),
            view_source=dict(file_source(views_path), pointer=f'/{original_offset}/views'))
    return evidence


def build_index(native_path, partition_path, scene_id, method='consensus_and_fragment_recovery',
                candidates_path=None, views_path=None):
    native, partition = load_file(native_path), load_file(partition_path)
    if 'place_to_room' not in partition:
        partition = partition.get('methods', partition)[method]
    sources = dict(native_graph=file_source(native_path), partition=file_source(partition_path), method=method)
    index = RoomQueryIndex.from_hydra(native, partition, scene_id, sources=sources)
    if (candidates_path is None) != (views_path is None):
        raise ValueError('Both candidate predictions and original view records are required')
    if candidates_path is not None:
        evidence = semantic_records(index, candidates_path, views_path)
        index = RoomQueryIndex.from_hydra(native, partition, scene_id, sources=sources, evidence=evidence)
    return index
