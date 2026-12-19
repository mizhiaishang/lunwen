from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import geometry as geo


def partition(raw, voxels, floors=(0.0,), supernav=None):
    floors = np.asarray(sorted(floors), dtype=float)
    if not len(floors) or not np.all(np.isfinite(floors)) or np.any(np.diff(floors) <= 0):
        raise ValueError('Specify distinct, finite floor heights')
    nodes, facts = geo.place_facts(raw)
    if not nodes or raw.get('directed'):
        raise ValueError('Expected undirected Hydra Place nodes')
    identities = sorted(nodes)
    edges = sorted(facts)
    positions = np.array([nodes[place]['position'] for place in identities], dtype=float)
    clearances = np.array([nodes[place]['distance'] for place in identities], dtype=float)
    resolution, indices, distances = geo.load_voxels(Path(voxels))
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0 or not np.isfinite(distances).all():
        raise ValueError('Invalid voxel resolution or distances')
    graph = geo.make_graph(identities, positions, edges, facts, resolution)
    ownership = np.searchsorted(floors, positions[:, 2] + resolution, side='right') - 1
    ownership = np.maximum(ownership, 0)
    labels = np.zeros(len(identities), dtype=int)
    for level, floor in enumerate(floors):
        members = np.flatnonzero(ownership == level)
        if not len(members):
            continue
        local = graph[members][:, members]
        _, components = connected_components(local, directed=False)
        proposals = []
        for lower, upper, minimum in geo.PROJECTIONS:
            grid, origin = geo.column_grid(indices, distances, resolution, floor, lower, upper, minimum)
            if supernav is None:
                free = grid == geo.FREE
                raster = geo.segment(free, geo.clearance(free), max(1.0, 0.2 / resolution))
            else:
                _, _, raster = geo.run_supernav(Path(supernav), grid, resolution)
            basins = geo.read_labels(positions[members], raster, origin, resolution)
            proposals.append(geo.group_places(local, components, clearances[members], basins))
        fallback = geo.connected_rooms(local, proposals[0])
        consensus = geo.room_consensus(local, components, proposals)
        cores = geo.expand_cores(local, consensus, geo.MIN_CORE_PLACES, fallback)
        bridges = geo.fragment_edges(positions[members], components, indices, distances, resolution)
        augmented = geo.with_fragment_edges(local, bridges, clearances[members], resolution)
        rooms = geo.expand_cores(augmented, cores, 1)
        positive = rooms > 0
        labels[members[positive]] = rooms[positive] + labels.max()
    return geo.topology(geo.parent_map(identities, labels), edges)
