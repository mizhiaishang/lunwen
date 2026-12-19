import hashlib
import json
import math
from collections import Counter, defaultdict, deque


SCHEMA = 'room-query-index/v1'


def identity(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value):
        raise ValueError('Node IDs must be nonempty text or integers')
    return str(value)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class RoomQueryIndex:
    def __init__(self, scene_id, places, edges, parents, sources=None, evidence=None):
        self.scene_id = identity(scene_id)
        self.places = {}
        for key, attributes in places.items():
            node = identity(key)
            position = list(attributes['position'])
            clearance = attributes.get('clearance')
            if len(position) != 3 or not all(math.isfinite(number) for number in position):
                raise ValueError(f'Invalid position for Place {node}')
            if clearance is not None and (not math.isfinite(clearance) or clearance < 0):
                raise ValueError(f'Invalid clearance for Place {node}')
            if node in self.places:
                raise ValueError(f'Duplicate Place {node}')
            self.places[node] = dict(position=position, clearance=clearance)
        if not self.places:
            raise ValueError('Empty Place layer')
        self.parents = {identity(node): identity(room) for node, room in parents.items()}
        if len(self.parents) != len(parents) or not self.parents.keys() <= self.places.keys():
            raise ValueError('Partition references duplicate or unknown Places')
        self.edges = set()
        self.graph = {node: set() for node in self.places}
        for first, second in edges:
            first, second = identity(first), identity(second)
            if first not in self.places or second not in self.places or first == second:
                raise ValueError('Invalid original Place edge')
            self.edges.add(tuple(sorted((first, second))))
            self.graph[first].add(second)
            self.graph[second].add(first)
        self.members = defaultdict(set)
        for node, room in self.parents.items():
            self.members[room].add(node)
        self.components = {}
        self.component_members = defaultdict(set)
        for node in sorted(self.parents):
            if node in self.components:
                continue
            self.components[node] = node
            pending = [node]
            while pending:
                current = pending.pop()
                self.component_members[node].add(current)
                for other in sorted(self.graph[current]):
                    if other not in self.components and self.parents.get(other) == self.parents[node]:
                        self.components[other] = node
                        pending.append(other)
        self.transitions = defaultdict(set)
        self.crossing_edges = []
        for first, second in sorted(self.edges):
            left, right = self.parents.get(first), self.parents.get(second)
            if left is None or right is None or left == right:
                continue
            first_component, second_component = self.components[first], self.components[second]
            self.transitions[left, right].add((first_component, second_component))
            self.transitions[right, left].add((second_component, first_component))
            self.crossing_edges.append(dict(rooms=[left, right], places=[first, second],
                                             components=[first_component, second_component]))
        self.sources = sources or {}
        self.evidence = evidence or {}
        if not self.evidence.keys() <= self.members.keys():
            raise ValueError('Semantic evidence references an unknown Room')
        for room, record in self.evidence.items():
            for view in record.get('views', []):
                if self.parents.get(identity(view['place_id'])) != room:
                    raise ValueError('Semantic observer and partition disagree')
        self.graph_version = fingerprint(dict(scene_id=self.scene_id, places=self.places,
                                              original_place_edges=sorted(self.edges), place_to_room=self.parents))
        self.evidence_version = fingerprint(self.evidence)

    @classmethod
    def from_hydra(cls, raw, partition, scene_id, sources=None, evidence=None):
        if raw.get('directed', False):
            raise ValueError('Expected an undirected Hydra Place graph')
        places = {}
        for node in raw['nodes']:
            if node['layer'] != 3:
                continue
            key = identity(node['id'])
            if key in places:
                raise ValueError(f'Duplicate Hydra Place {key}')
            places[key] = dict(position=node['attributes']['position'],
                               clearance=node['attributes'].get('distance'))
        edges = [(identity(edge['source']), identity(edge['target'])) for edge in raw['edges']
                 if identity(edge['source']) in places and identity(edge['target']) in places
                 and edge['source'] != edge['target']]
        index = cls(scene_id, places, edges, partition['place_to_room'], sources, evidence)
        if partition.get('scene', scene_id) != scene_id:
            raise ValueError('Partition belongs to another scene')
        if 'room_edges' in partition:
            declared = {tuple(sorted(map(identity, pair))) for pair in partition['room_edges']}
            actual = {tuple(sorted(item['rooms'])) for item in index.crossing_edges}
            if declared != actual:
                raise ValueError('Room adjacency lacks original Place-edge support')
        return index

    @classmethod
    def from_snapshot(cls, snapshot):
        if snapshot['schema'] != SCHEMA:
            raise ValueError('Unsupported Room query schema')
        index = cls(snapshot['scene_id'], snapshot['places'], snapshot['original_place_edges'],
                    snapshot['place_to_room'], snapshot['sources'], snapshot['semantic_evidence'])
        for field in ['graph_version', 'evidence_version', 'component_by_place', 'rooms', 'crossing_edges']:
            if index.to_dict()[field] != snapshot[field]:
                raise ValueError(f'Corrupt Room query snapshot field: {field}')
        return index

    def to_dict(self):
        rooms = {}
        for room, members in sorted(self.members.items()):
            components = sorted({self.components[node] for node in members})
            rooms[room] = dict(place_ids=sorted(members), components=[dict(id=component,
                place_count=len(self.component_members[component])) for component in components])
        return dict(schema=SCHEMA, scene_id=self.scene_id, graph_version=self.graph_version,
                    evidence_version=self.evidence_version, sources=self.sources, places=self.places,
                    original_place_edges=[list(edge) for edge in sorted(self.edges)], place_to_room=self.parents,
                    component_by_place=self.components, rooms=rooms, crossing_edges=self.crossing_edges,
                    semantic_evidence=self.evidence)

    def context(self):
        return dict(scene_id=self.scene_id, graph_version=self.graph_version,
                    evidence_version=self.evidence_version)

    def place(self, place_id):
        node = identity(place_id)
        status = 'not_found' if node not in self.places else ('assigned' if node in self.parents else 'unassigned')
        return dict(self.context(), status=status, place_id=node, room_id=self.parents.get(node),
                    component_id=self.components.get(node), attributes=self.places.get(node))

    def neighbors(self, room_id):
        room = identity(room_id)
        if room not in self.members:
            return dict(self.context(), status='not_found', room_id=room, neighbors=[])
        neighbors = defaultdict(list)
        for edge in self.crossing_edges:
            if room in edge['rooms']:
                offset = edge['rooms'].index(room)
                target = edge['rooms'][1 - offset]
                neighbors[target].append(dict(source_place=edge['places'][offset],
                    target_place=edge['places'][1 - offset], source_component=edge['components'][offset],
                    target_component=edge['components'][1 - offset]))
        return dict(self.context(), status='candidates', room_id=room,
                    neighbors=[dict(room_id=target, witnesses=neighbors[target]) for target in sorted(neighbors)])

    def _witness(self, sequence, start_place, goal_place):
        starts = [start_place] if start_place is not None else sorted(self.members[sequence[0]])
        pending = deque((node, 0) for node in starts)
        previous = {state: None for state in pending}
        while pending:
            node, step = pending.popleft()
            if step == len(sequence) - 1 and (goal_place is None or node == goal_place):
                path = []
                state = node, step
                while state is not None:
                    path.append(state[0])
                    state = previous[state]
                return path[::-1]
            for other in sorted(self.graph[node]):
                room = self.parents.get(other)
                if room == sequence[step]:
                    following = step
                elif step + 1 < len(sequence) and room == sequence[step + 1]:
                    following = step + 1
                else:
                    continue
                state = other, following
                if state not in previous:
                    previous[state] = node, step
                    pending.append(state)
        return []

    def sequence(self, room_ids, start_place=None, goal_place=None):
        if isinstance(room_ids, (str, bytes)):
            raise ValueError('Room sequence must be a list')
        sequence = list(map(identity, room_ids))
        if not sequence or any(left == right for left, right in zip(sequence, sequence[1:])):
            raise ValueError('Expected a nonempty Room sequence without adjacent duplicates')
        start_place = identity(start_place) if start_place is not None else None
        goal_place = identity(goal_place) if goal_place is not None else None
        result = dict(self.context(), status='unconfirmed', room_sequence=sequence, place_path=[],
                      start_place=start_place, goal_place=goal_place)
        if any(room not in self.members for room in sequence):
            return dict(result, reason='unknown_room')
        for name, node, expected in [('start', start_place, sequence[0]), ('goal', goal_place, sequence[-1])]:
            if node is not None:
                if node not in self.places:
                    return dict(result, reason=f'{name}_not_found')
                if node not in self.parents:
                    return dict(result, reason=f'{name}_unassigned')
                if self.parents[node] != expected:
                    return dict(result, reason=f'{name}_room_mismatch')
        active = ({self.components[start_place]} if start_place is not None else
                  {self.components[node] for node in self.members[sequence[0]]})
        for left, right in zip(sequence, sequence[1:]):
            active = {target for source, target in self.transitions.get((left, right), ()) if source in active}
        supported = bool(active) and (goal_place is None or self.components[goal_place] in active)
        witness = self._witness(sequence, start_place, goal_place)
        if supported != bool(witness):
            raise RuntimeError('Component propagation and original-graph search disagree')
        return dict(result, status='supported' if supported else 'unconfirmed',
                    reason='original_place_path' if supported else 'no_path_for_this_sequence', place_path=witness)

    def semantic(self, room_id):
        room = identity(room_id)
        record = self.evidence.get(room)
        return dict(self.context(), status='candidate' if record else 'unknown', room_id=room,
                    evidence=record, reason='frozen_prediction' if record else 'no_semantic_observation')

    def building(self):
        predicted = Counter(record['primary_type'] for record in self.evidence.values())
        states = Counter(record['review_state'] for record in self.evidence.values())
        return dict(self.context(), room_count=len(self.members), assigned_places=len(self.parents),
                    unassigned_places=len(self.places) - len(self.parents), rooms=sorted(self.members),
                    rooms_with_semantic_evidence=len(self.evidence), predicted_room_types=dict(predicted),
                    review_states=dict(states), scope='observed_snapshot_only')

    def query(self, request):
        for field in ['scene_id', 'graph_version']:
            if request.get(field) != self.context()[field]:
                raise ValueError(f'Query {field} does not match this snapshot')
        kind = request['kind']
        if kind == 'place':
            return self.place(request['place_id'])
        if kind == 'neighbors':
            return self.neighbors(request['room_id'])
        if kind == 'sequence':
            return self.sequence(request['room_sequence'], request.get('start_place'), request.get('goal_place'))
        if kind == 'evidence':
            if request.get('evidence_version') != self.evidence_version:
                raise ValueError('Query evidence_version does not match this snapshot')
            return self.semantic(request['room_id'])
        if kind == 'building':
            return self.building()
        raise ValueError(f'Unknown query kind {kind}')
