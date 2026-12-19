from pathlib import Path

import numpy as np


def classify(scene, labels, observations, review=None):
    if not labels or len(set(labels)) != len(labels) or not observations:
        raise ValueError('Provide distinct categories and at least one observed room')
    scores = []
    for row in observations:
        matrix = np.asarray(row['scores'], dtype=float)
        if matrix.shape != (len(row['views']), len(labels)) or not len(matrix) or not np.isfinite(matrix).all():
            raise ValueError('Expected finite scores, one row per view and one column per label')
        scores.append(matrix)
    bias = np.concatenate(scores).mean(axis=0)
    candidates, views = [], []
    for record, matrix in zip(observations, scores, strict=True):
        first = labels[int((matrix - bias).mean(axis=0).argmax())]
        counts = np.bincount(matrix.argmax(axis=1), minlength=len(labels))
        tied = np.flatnonzero(counts == counts.max())
        second = labels[int(tied[matrix.mean(axis=0)[tied].argmax()])]
        room = str(record['room_id'])
        original = dict(scene=scene, room_id=room, views=record['views'])
        if first == second:
            branch = dict(type=first, skipped_agreement=True)
        else:
            if review is None:
                raise ValueError(f'Room {room}: conflicting predictions need a reviewer')
            branch = review(record, first, second)
            values = branch['mean_log_probabilities']
            if len(values) != 3 or not np.isfinite(values).all():
                raise ValueError('A/B/C scores must be finite')
            branch = dict(branch, type=first if values[0] >= values[1] else second,
                          conditional_on_candidates=True)
        candidates.append(dict(scene=scene, room_id=room, triggered=first != second,
                               frame_centering_all_views_mean=dict(type=first),
                               raw_all_views_vote=dict(type=second), fixed_view_conditional_verification=branch))
        views.append(original)
    return candidates, views


def local_reviewer(model, image_dir):
    from functools import lru_cache

    from PIL import Image

    from .vision import verifier, verify

    directory = Path(image_dir).resolve(strict=True)
    load = lru_cache(maxsize=1)(verifier)

    def review(record, first, second):
        indices = record['selections']['hov_2']
        if not indices or len(indices) > 2 or any(type(pos) is not int or pos < 0 for pos in indices):
            raise ValueError('Expected one or two representative view indices')
        names = [record['views'][pos]['image'] for pos in indices]
        photos = []
        for name in names:
            path = (directory / name).resolve(strict=True)
            if not path.is_relative_to(directory):
                raise ValueError('Image outside image directory')
            with Image.open(path) as image:
                photos.append(image.convert('RGB'))
        return dict(verify(photos, first, second, *load(model)), images=names)

    return review
