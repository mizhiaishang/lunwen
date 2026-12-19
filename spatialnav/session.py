from pathlib import Path

from .behavior.binding import PROMPT, Reader
from .mapping.snapshot import build_index
from .memory.delivery import Budget, query, resolve
from .memory.evidence import Sources, digest
from .memory.index import SpatialMemoryIndex
from .memory.report import summary
from .memory.retriever import Retriever
from .memory.stream import SourceFiles, export_scene
from .memory.task import SCHEMA


class ByteBudget(Budget):
    def __init__(self, system):
        self.system = system
        self.overhead = self.count(system) + 16

    def count(self, text):
        return len(text.encode('utf-8'))


class Session:
    def __init__(self, directory, scene, tokenizer=None):
        self.root = Path(directory).resolve(strict=True)
        self.graph = build_index(self.root / 'dsg.json', self.root / 'partition.json', scene,
                                 candidates_path=self.root / 'candidates.json', views_path=self.root / 'views.json')
        self.index = SpatialMemoryIndex.from_snapshot(self.graph.to_dict())
        self.snapshot = export_scene(self.index, Sources(self.index, self.root))
        self.scope = self.snapshot['scope']
        self.store = SourceFiles(self.root)
        self.engine = Retriever(self.snapshot)
        self.reader = Reader(self.engine, self.store)
        self.meter = Budget(tokenizer, PROMPT) if tokenizer else ByteBudget(PROMPT)
        self.unit = 'tokens' if tokenizer else 'bytes'

    def request(self, start, categories, action='revisit', identity=None):
        if identity is not None and (action != 'revisit' or len(categories) != 1):
            raise ValueError('A lock requires exactly one revisit target')
        if start not in self.engine.adj:
            raise ValueError('Unknown start Place')
        roles = [dict(action=action, category=category) for category in categories]
        if identity is not None:
            roles[0]['observation_id'] = identity
        task = dict(self.scope, schema=SCHEMA, delivery='goal_ref', start_place=start,
                    start_place_state='confirmed', roles=roles)
        return dict(task, query_id='local:' + digest(task)[:20])

    def ask(self, task, cap=None, limit=5, mode='adaptive'):
        if cap is None:
            cap = 1024 if self.unit == 'tokens' else 4096
        reply = query(self.engine, task, self.store.read, self.meter, cap,
                      read_limit=limit, bind_limit=limit, mode=mode)
        if reply['status'] == 'supported':
            resolve(self.engine, task, self.store.read, reply)
        return reply

    def report(self, reply):
        record = summary(reply)
        record['budget_unit'] = self.unit
        record['estimated_input'] = record.pop('tokens')
        for row in record['results']:
            row['review_state'] = self.graph.evidence[row['room']]['review_state']
        return record

    def run(self, task, reply, event='none', role=0, offset=0, planner=None, mode='tour'):
        from .behavior.engine import Event
        from .behavior.planner import execute
        return execute(task, self.reader, self.store.read, reply, mode, 'local', Event(event, role, offset), planner)
