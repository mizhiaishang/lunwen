import json
from pathlib import Path

from .mapping.partition import partition
from .mapping.semantics import classify


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def generate(folder, supernav=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    nodes, edges = [], []
    for row in range(3):
        for col in range(8):
            number = row * 8 + col
            position = [0.5 + col + (0.6 if col >= 4 else 0), 1.0 + row, 1.2]
            nodes.append(dict(layer=3, id=number, attributes=dict(position=position, distance=0.8)))
            if col and (col != 4 or row == 1):
                edges.append(dict(source=number-1, target=number, info=dict(weight=0.7)))
            if row:
                edges.append(dict(source=number-8, target=number, info=dict(weight=0.8)))
    graph = dict(directed=False, nodes=nodes, edges=edges)
    write_json(folder / 'dsg.json', graph)
    with (folder / 'voxels.csv').open('x', encoding='ascii') as stream:
        stream.write('0.1\n')
        for col in range(-1, 87):
            for row in range(-1, 41):
                free = 0 <= col < 86 and 0 <= row < 40 and (col < 40 or col >= 46 or 15 <= row < 25)
                for height in (10, 12, 16, 18, 20, 22, 24):
                    stream.write(f'{col},{row},{height},{0.3 if free else -0.05}\n')
    layout = partition(graph, folder / 'voxels.csv', supernav=supernav)
    write_json(folder / 'partition.json', layout)
    parents = layout['place_to_room']
    if len(set(parents.values())) != 2 or parents['10'] == parents['14']:
        raise ValueError('Expected two distinct rooms')
    rows = []
    for category, places, score in [('hallway', ['10', '18'], [0.9, 0.1]), ('office', ['14', '22'], [0.2, 0.8])]:
        views = [dict(place_id=place, timestamp_ns=1000 + int(place), image=f'{category}-{place}.png')
                 for place in places]
        rows.append(dict(room_id=parents[places[0]], scores=[score, score], views=views))
    inputs = dict(scene='demo', labels=['hallway', 'office'], observations=rows)
    write_json(folder / 'scores.json', inputs)
    candidates, views = classify(**inputs)
    write_json(folder / 'candidates.json', candidates)
    write_json(folder / 'views.json', views)
    return layout
