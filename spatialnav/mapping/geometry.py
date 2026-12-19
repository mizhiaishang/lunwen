import json
from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform
from skimage.morphology import h_maxima, local_maxima
from skimage.segmentation import watershed

from .supernav import OCCUPIED, run_supernav

UNKNOWN, FREE = -1, 0


MIN_BASIN_COMPONENT = 10


MIN_SEED_CLEARANCE_M = 0.43


MIN_SEED_SUPPORT = 3


HEIGHT_BAND_M = (0.90, 2.40)


PROJECTIONS = ((*HEIGHT_BAND_M, 2), (1.55, 2.50, 3), (1.65, 2.15, 1))


MIN_CORE_PLACES = 8


MAX_BRIDGE_LENGTH_M = 2.50


MAX_BRIDGE_RISE_M = 1.10


MIN_OBSERVED_FRACTION = 0.95


def clearance(mask):
    return ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]


def segment(free, distance, prominence):
    surface = np.pad(distance, 1)
    peaks = local_maxima(surface) & h_maxima(surface, prominence)
    markers, count = ndi.label(peaks[1:-1, 1:-1] & free)
    components, _ = ndi.label(free)
    seeded = set(components[markers > 0])
    for component, window in enumerate(ndi.find_objects(components), 1):
        if component not in seeded:
            count += 1
            local_distance = np.where(components[window] == component, distance[window], -1)
            markers[window].flat[local_distance.argmax()] = count
    return watershed(-distance, markers, mask=free)


def place_facts(graph):
    nodes = {item['id']: item['attributes'] for item in graph['nodes'] if item['layer'] == 3}
    edges = {tuple(sorted((item['source'], item['target']))): item['info'] for item in graph['edges']
             if item['source'] in nodes and item['target'] in nodes}
    return nodes, edges


def load_voxels(path):
    with path.open() as stream:
        resolution = np.float32(stream.readline())
        values = np.loadtxt(stream, delimiter=',', dtype=np.float32, ndmin=2)
    indices = values[:, :3].astype(np.int32)
    return resolution, indices, values[:, 3]


def column_grid(indices, distances, resolution, floor, lower, upper, minimum_hits, occupied_fraction=0.0):
    heights = (indices[:, 2] + 0.5) * resolution - floor
    band = (heights >= lower) & (heights < upper)
    origin = indices[:, :2].min(axis=0) - 1
    shape = tuple((indices[:, :2].max(axis=0) - origin + 2)[::-1])
    cells = tuple((indices[band, :2] - origin)[:, ::-1].T)
    samples = distances[band]
    near_surface = (samples < 0) & (samples >= -2 * resolution)
    free_count = np.zeros(shape, dtype=int)
    surface_count = np.zeros(shape, dtype=int)
    np.add.at(free_count, cells, samples >= 0)
    np.add.at(surface_count, cells, near_surface)
    grid = np.full(shape, UNKNOWN, dtype=np.int8)
    grid[free_count > 0] = FREE
    enough_surface = surface_count >= minimum_hits
    enough_fraction = surface_count >= occupied_fraction * (free_count + surface_count)
    grid[enough_surface & enough_fraction] = OCCUPIED
    return grid, origin * resolution


def connected_rooms(graph, labels):
    connected = np.zeros_like(labels)
    next_room = 1
    for room in np.unique(labels[labels > 0]):
        members = np.flatnonzero(labels == room)
        count, parts = connected_components(graph[members][:, members], directed=False)
        connected[members] = next_room + parts
        next_room += count
    return connected


def read_labels(positions, labels, origin, resolution):
    cells = np.floor((positions[:, :2] - origin) / resolution).astype(int)
    inside = ((cells >= 0) & (cells < labels.shape[::-1])).all(axis=1)
    output = np.zeros(len(positions), dtype=int)
    output[inside] = labels[tuple(cells[inside, ::-1].T)]
    return output


def make_graph(identities, positions, edges, edge_facts, resolution):
    offsets = {identity: index for index, identity in enumerate(identities)}
    ends = np.asarray([(offsets[first], offsets[second]) for first, second in edges], dtype=int).reshape(-1, 2)
    rows, cols = ends.T
    length = np.linalg.norm(positions[rows] - positions[cols], axis=1)
    width = np.array([edge_facts[edge]['weight'] for edge in edges])
    costs = np.maximum(resolution, length) / np.maximum(resolution, width)
    graph = csr_matrix((costs, (rows, cols)), shape=(len(identities), len(identities)))
    return graph + graph.T


def group_places(graph, components, clearances, basin_labels):
    rooms = np.zeros(len(clearances), dtype=int)
    next_id = 1
    for component in np.unique(components):
        members = np.flatnonzero(components == component)
        if len(members) < MIN_BASIN_COMPONENT:
            continue
        candidates = members[clearances[members] >= MIN_SEED_CLEARANCE_M]
        seeds = [candidates[basin_labels[candidates] == basin]
                 for basin in np.unique(basin_labels[candidates]) if basin > 0]
        seeds = [group for group in seeds if len(group) >= MIN_SEED_SUPPORT]
        if len(seeds) < 2:
            rooms[members] = next_id
            next_id += 1
            continue
        distances = np.stack([dijkstra(graph, indices=group, min_only=True)[members] for group in seeds])
        rooms[members] = next_id + np.argmin(distances, axis=0)
        next_id += len(seeds)
    return rooms


def parent_map(identities, labels):
    return {place: int(room) for place, room in zip(identities, labels) if room > 0}


def topology(parents, edges):
    adjacent = {tuple(sorted((parents[first], parents[second]))) for first, second in edges
                if first in parents and second in parents and parents[first] != parents[second]}
    return {'place_to_room': {str(place): str(room) for place, room in parents.items()},
            'room_edges': [[str(first), str(second)] for first, second in sorted(adjacent)]}


def room_consensus(graph, components, proposals):
    labels = np.zeros(graph.shape[0], dtype=int)
    next_label = 1
    for component in np.unique(components):
        members = np.flatnonzero(components == component)
        if len(members) < MIN_BASIN_COMPONENT:
            continue
        votes = np.zeros((len(members), len(members)), dtype=float)
        joint = np.zeros_like(votes)
        for proposal in proposals:
            local = proposal[members]
            observed = (local[:, None] > 0) & (local[None, :] > 0)
            joint += observed
            votes += observed & (local[:, None] == local[None, :])
        disagreement = 1 - (votes + 0.75) / (joint + 1)
        np.fill_diagonal(disagreement, 0)
        hierarchy = linkage(squareform(disagreement, checks=False), method='complete')
        consensus = fcluster(hierarchy, t=0.5, criterion='distance')
        labels[members] = consensus + next_label - 1
        next_label += consensus.max()
    return connected_rooms(graph, labels)


def expand_cores(graph, labels, minimum_size, fallback=None):
    cores = [np.flatnonzero(labels == label) for label in np.unique(labels[labels > 0])]
    cores = [core for core in cores if len(core) >= minimum_size]
    if not cores:
        return labels.copy() if fallback is None else fallback.copy()
    distances = np.stack([dijkstra(graph, indices=core, min_only=True) for core in cores])
    output = np.where(np.isfinite(distances).any(axis=0), np.argmin(distances, axis=0) + 1, 0)
    return connected_rooms(graph, output)


def segment_cells(first, second, resolution):
    start, end = first / resolution, second / resolution
    displacement = end - start
    crossings = {0.0, 1.0}
    for axis, difference in enumerate(displacement):
        if difference == 0:
            continue
        low, high = sorted((start[axis], end[axis]))
        planes = np.arange(np.floor(low) + 1, np.ceil(high))
        crossings.update(fraction for fraction in (planes - start[axis]) / difference if 0 < fraction < 1)
    stops = np.array(sorted(crossings))
    middle = (stops[:-1] + stops[1:]) / 2
    points = np.vstack((start, start + middle[:, None] * displacement, end))
    return np.unique(np.floor(points).astype(int), axis=0)


def fragment_edges(positions, components, indices, distances, resolution):
    minimum = indices.min(axis=0)
    shape = tuple(indices.max(axis=0) - minimum + 1)
    observed = np.zeros(shape, dtype=np.int8)
    observed[tuple((indices - minimum).T)] = np.where(distances >= 0, 1, -1)
    sizes = np.bincount(components)
    bridges = []
    pairs = cKDTree(positions).query_pairs(MAX_BRIDGE_LENGTH_M, output_type='ndarray')
    for first, second in sorted(map(tuple, pairs)):
        left, right = components[first], components[second]
        if left == right or min(sizes[left], sizes[right]) >= MIN_BASIN_COMPONENT:
            continue
        if abs(positions[first, 2] - positions[second, 2]) > MAX_BRIDGE_RISE_M:
            continue
        cells = segment_cells(positions[first], positions[second], resolution) - minimum
        inside = ((cells >= 0) & (cells < shape)).all(axis=1)
        states = observed[tuple(cells[inside].T)]
        fraction = np.count_nonzero(states == 1) / len(cells)
        if np.any(states < 0) or fraction < MIN_OBSERVED_FRACTION:
            continue
        length = float(np.linalg.norm(positions[first] - positions[second]))
        bridges.append((int(first), int(second), length, fraction))
    return bridges


def with_fragment_edges(graph, bridges, clearance, resolution):
    rows, columns, weights = [], [], []
    for first, second, length, _ in bridges:
        cost = max(resolution, length) / max(resolution, min(clearance[first], clearance[second]))
        rows.extend((first, second))
        columns.extend((second, first))
        weights.extend((cost, cost))
    return graph + csr_matrix((weights, (rows, columns)), shape=graph.shape)
