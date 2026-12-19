import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .mapping.revisit import METHODS, RETRIEVAL_DEPTH, WEIGHTS_SHA256, encode, register, replay


def replay_scans(clouds, vectors, positions, stamps, episodes, offsets, method, depth):
    count = len(clouds)
    if not count or clouds.ndim != 3 or clouds.shape[2] != 3 or not clouds.shape[1]:
        raise ValueError('Expected nonempty N x P x 3 clouds')
    if vectors.ndim != 2 or len(vectors) != count or positions.shape != (count, 3):
        raise ValueError('Descriptor and position counts must match the scans')
    if not all(array.shape == (count,) for array in (stamps, episodes, offsets)):
        raise ValueError('Expected one stamp, episode and offset per scan')
    if not all(np.isfinite(array).all() for array in (clouds, vectors, positions, stamps, episodes, offsets)):
        raise ValueError('Input contains non-finite values')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError('Expected normalized descriptors')
    if episodes[0] != 0 or not np.any(episodes > 0) or np.any(episodes[1:] < episodes[:-1]):
        raise ValueError('Start with episode zero, then provide chronological revisits')
    if np.any(stamps[1:] <= stamps[:-1]) or method not in METHODS or depth < 1:
        raise ValueError('Check time order, method and retrieval depth')

    @lru_cache(maxsize=512)
    def pair_geometry(query, anchor):
        return register(clouds[anchor], clouds[query])

    events, summary = replay(vectors, positions, stamps, episodes, offsets, method, pair_geometry, depth)
    return dict(method=method, depth=depth, summary=summary, events=events)


def replay_files(samples, embeddings, method, depth):
    with np.load(samples, allow_pickle=False) as source, np.load(embeddings, allow_pickle=False) as encoded:
        if str(encoded['weights_sha256']) != WEIGHTS_SHA256:
            raise ValueError('Unexpected MinkLoc3D weight fingerprint')
        if not np.array_equal(source['stamp_ns'], encoded['stamp_ns']):
            raise ValueError('Descriptor timestamps do not match the scans')
        return replay_scans(source['clouds'], encoded['descriptors'], source['reference_xyz'],
                            source['stamp_ns'], source['episode'], source['target_s'], method, depth)


def demo():
    generator = np.random.default_rng(7)
    first = generator.normal(size=(512, 3))
    second = first + [0, 0, 8]
    clouds = np.stack([first, second, first, second + [0, 0, 8]])
    vectors = np.array([[1., 0.], [0., 1.], [0.6, 0.8], [0., 1.]])
    positions = np.array([[0., 0., 0.], [8., 0., 0.], [0.1, 0., 0.], [16., 0., 0.]])
    return replay_scans(clouds, vectors, positions, np.arange(4) + 1, np.array([0, 0, 1, 1]),
                        np.arange(4), 'descriptor_then_geometry', RETRIEVAL_DEPTH)


def main():
    parser = argparse.ArgumentParser(prog='python -m spatialnav.revisit')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('demo', help='Run registration with synthetic descriptors')
    encoder = commands.add_parser('encode', help='Encode scans with a local MinkLoc3D installation')
    encoder.add_argument('source', type=Path)
    encoder.add_argument('clouds', type=Path)
    encoder.add_argument('output', type=Path)
    encoder.add_argument('--scale-m', type=float, default=12.0)
    registry = commands.add_parser('replay')
    registry.add_argument('samples', type=Path)
    registry.add_argument('embeddings', type=Path)
    registry.add_argument('--method', choices=METHODS, default='descriptor_then_geometry')
    registry.add_argument('--depth', type=int, default=RETRIEVAL_DEPTH)
    registry.add_argument('--events', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'encode':
            if args.output.suffix != '.npz' or args.output.exists():
                parser.error('Use a new .npz output file')
            if args.scale_m <= 0 or not np.isfinite(args.scale_m):
                parser.error('Choose a positive finite scale')
            encode(args)
            return
        if args.command == 'demo':
            result = demo()
        else:
            result = replay_files(args.samples, args.embeddings, args.method, args.depth)
            if not args.events:
                result.pop('events')
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
