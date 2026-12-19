from collections import deque
from functools import lru_cache

from .stream import Memory


class Retriever(Memory):
    def __init__(self, snapshot):
        super().__init__(snapshot)
        self.distances = lru_cache(maxsize=128)(self._distances)

    def _distances(self, start):
        distances = {start: 0}
        pending = deque([start])
        while pending:
            place = pending.popleft()
            for neighbor in self.adj[place]:
                if neighbor not in distances:
                    distances[neighbor] = distances[place] + 1
                    pending.append(neighbor)
        return distances

    def proposals(self, task, role):
        category = role['category'].casefold()
        rooms = self.by_category.get(category, ())
        if not rooms:
            return [], 'category_absent', 0
        if role['action'] == 'confirm':
            return [], 'independent_confirmation', 0
        if role['action'] == 'history':
            return [(room, None) for room in rooms], 'record_source', 0
        start = task.get('start_place')
        if task.get('start_place_state') != 'confirmed' or start not in self.components:
            return [], 'confirmed_start', 0
        component = self.components[start]
        locked = role.get('observation_id')
        if locked:
            if locked not in self.views or self.views[locked][0] not in rooms:
                return [], 'observation_identity', 1
            room, place = self.views[locked][:2]
            entries = [(room, locked)] if self.components[place] == component else []
            return entries, 'unreachable', 1
        distances = self.distances(start)
        groups = self.postings.get((category, component), {})
        ranked = sorted((distances[self.views[identity][1]], room, identity)
                        for room, identities in groups.items() for identity in identities)
        return [(room, identity) for _, room, identity in ranked], 'unreachable', len(ranked)

    def search_role(self, task, position, read, policy, read_limit, bind_limit):
        if policy != 'scoped':
            return super().search_role(task, position, read, policy, read_limit, bind_limit)
        entries, reason, count = self.proposals(task, task['roles'][position])
        audit = dict(metadata=count, attempts=0, skipped=0, events=[])
        rejected = set()
        for room, identity in entries:
            if room in rejected:
                audit['skipped'] += 1
                continue
            if audit['attempts'] >= min(read_limit, bind_limit):
                return None, 'resource_exhausted', audit
            result = self.bind(task, position, room, identity, read)
            audit['attempts'] += 1
            audit['events'].append([room, identity, result.reason or 'valid'])
            if result.evidence:
                return result.evidence, '', audit
            if reason != 'view_source':
                reason = result.reason
            if result.shared:
                rejected.add(room)
        return None, reason, audit
