import hashlib
import sys
from collections import Counter
from itertools import combinations
from time import perf_counter
from types import SimpleNamespace

import numpy as np


POSITIVE_M = 1.0


NEGATIVE_M = 3.0


METHODS = ('geometry', 'descriptor', 'descriptor_then_geometry')


MIN_OVERLAP = 0.55


MAX_TRANSLATION_M = 2.0


RETRIEVAL_DEPTH = 3


WEIGHTS_SHA256 = 'e64de44c16a25cdb365c0e970783d135e9e11a256e76847db4b26ee1a99c35a7'


def encode(args):
    import MinkowskiEngine as ME
    import torch

    source = args.source.resolve()
    sys.path.insert(0, str(source))
    from misc.utils import ModelParams
    from models.model_factory import model_factory

    params = ModelParams(source / 'models' / 'minkloc3d.txt')
    weight_path = source / 'weights' / 'minkloc3d_refined.pth'
    digest = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError('Unexpected upstream MinkLoc3D weights')
    torch.set_num_threads(2)
    model = model_factory(SimpleNamespace(model_params=params))
    model.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    with np.load(args.clouds) as data:
        clouds, stamps = data['clouds'], data['stamp_ns']
    embeddings, encoding_seconds = [], []
    with torch.no_grad():
        for cloud in clouds:
            started = perf_counter()
            points = torch.from_numpy(cloud / args.scale_m)
            coords = ME.utils.sparse_quantize(coordinates=points, quantization_size=params.mink_quantization_size)
            coords = ME.utils.batched_coordinates([coords])
            features = torch.ones((len(coords), 1), dtype=torch.float32)
            vector = model({'coords': coords, 'features': features})
            embeddings.append(torch.nn.functional.normalize(vector, dim=1).cpu().numpy()[0])
            encoding_seconds.append(perf_counter() - started)
    descriptors = np.stack(embeddings)
    if not np.isfinite(descriptors).all() or not np.allclose(np.linalg.norm(descriptors, axis=1), 1.0):
        raise ValueError('Invalid normalized MinkLoc3D descriptors')
    np.savez_compressed(args.output, descriptors=descriptors, stamp_ns=stamps,
                        weights_sha256=digest, cloud_normalization_m=args.scale_m, encoding_seconds=encoding_seconds)
    print(f'Encoded {len(descriptors)} scans with {descriptors.shape[1]} features each, weight SHA-256 {digest}')


def register(first, second):
    from scipy.spatial import cKDTree

    first, second = first[::4], second[::4]
    reference = cKDTree(first)
    best = None
    for yaw in np.arange(4) * np.pi / 2:
        rotation = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        aligned = second.copy()
        aligned[:, :2] = aligned[:, :2] @ rotation
        translation = np.zeros(2)
        for _ in range(8):
            distances, neighbors = reference.query(aligned)
            close = distances <= 0.6
            if np.count_nonzero(close) < 40:
                break
            moving, fixed = aligned[close, :2], first[neighbors[close], :2]
            moving_center, fixed_center = moving.mean(axis=0), fixed.mean(axis=0)
            left, _, right = np.linalg.svd((moving - moving_center).T @ (fixed - fixed_center))
            correction = np.diag([1, np.linalg.det(left @ right)])
            step = left @ correction @ right
            offset = fixed_center - moving_center @ step
            aligned[:, :2] = aligned[:, :2] @ step + offset
            translation = translation @ step + offset
        forward = reference.query(aligned)[0]
        reverse = cKDTree(aligned).query(first)[0]
        overlap = min(np.mean(forward <= 0.30), np.mean(reverse <= 0.30))
        entry = {'overlap': float(overlap), 'translation_m': float(np.linalg.norm(translation))}
        if best is None or overlap > best['overlap']:
            best = entry
    return best


def qualified(result):
    return result['overlap'] >= MIN_OVERLAP and result['translation_m'] <= MAX_TRANSLATION_M


def replay(vectors, positions, stamps, episodes, offsets, method, pair_geometry, depth):
    gallery = np.flatnonzero(episodes == 0)
    anchors = list(gallery)
    assigned = {int(index): int(index) for index in gallery}
    records = []
    for query in np.flatnonzero(episodes > 0):
        eligible = [anchor for anchor in anchors if episodes[anchor] < episodes[query]]
        if any(stamps[anchor] >= stamps[query] for anchor in eligible):
            raise ValueError('The current observation has a future node in its registry')
        if method == 'geometry':
            candidates = [(anchor, pair_geometry(int(query), int(anchor))) for anchor in eligible]
            accepted = [item for item in candidates if qualified(item[1])]
            best = max(accepted, key=lambda item: (item[1]['overlap'], -item[1]['translation_m']), default=None)
            match = best[0] if best else None
            registration_count = len(candidates)
        else:
            ordering = np.argsort(-(vectors[eligible] @ vectors[query]), kind='stable')
            retrieved = [eligible[index] for index in ordering[:depth]]
            if method == 'descriptor':
                match = retrieved[0] if retrieved else None
                registration_count = 0
            else:
                registration_count, match = 0, None
                for candidate in retrieved:
                    registration_count += 1
                    if qualified(pair_geometry(int(query), int(candidate))):
                        match = candidate
                        break

        distances = np.linalg.norm(positions[eligible, :2] - positions[query, :2], axis=1)
        if match is None:
            if np.any(distances <= POSITIVE_M):
                outcome = 'created_duplicate'
            elif np.all(distances >= NEGATIVE_M):
                outcome = 'created_new'
            else:
                outcome = 'created_ambiguous'
            anchors.append(query)
            assigned[int(query)] = int(query)
            reuse_distance = None
        else:
            reuse_distance = float(np.linalg.norm(positions[match, :2] - positions[query, :2]))
            if reuse_distance <= POSITIVE_M:
                outcome = 'correct_reuse'
            elif reuse_distance >= NEGATIVE_M:
                outcome = 'wrong_reuse'
            else:
                outcome = 'uncertain_reuse'
            assigned[int(query)] = int(match)
        records.append({'method': method, 'episode': int(episodes[query]), 'target_s': int(offsets[query]),
                        'stamp_ns': int(stamps[query]), 'node_id': f'place_{assigned[int(query)]}',
                        'action': 'create' if match is None else 'reuse', 'outcome': outcome,
                        'reuse_distance_m': reuse_distance, 'historical_candidates': len(eligible),
                        'registrations': registration_count, 'registry_size': len(anchors)})

    cross_episode = Counter()
    for first, second in combinations(assigned, 2):
        if episodes[first] == episodes[second]:
            continue
        distance = np.linalg.norm(positions[first, :2] - positions[second, :2])
        if distance <= POSITIVE_M:
            cross_episode['same_location_pairs'] += 1
            cross_episode['split_across_ids'] += assigned[first] != assigned[second]
        elif distance >= NEGATIVE_M:
            cross_episode['distant_pairs'] += 1
            cross_episode['merged_into_same_id'] += assigned[first] == assigned[second]
    summary = {'initial_nodes': len(gallery), 'final_nodes': len(anchors), 'queries': len(records),
               'outcomes': dict(Counter(row['outcome'] for row in records)),
               'registration_calls': sum(row['registrations'] for row in records),
               'cross_episode_consistency': dict(cross_episode)}
    return records, summary
