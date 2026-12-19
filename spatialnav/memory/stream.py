from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

from .evidence import compact, digest
from .packing import ContextCompiler
from .task import Prepared, SCOPE, validate


POLICIES = ('category', 'summary', 'retry', 'blind', 'round_robin', 'scoped', 'round_scoped')


class SourceFiles:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = {}

    def read(self, reference):
        try:
            path = (self.root / reference['file']).resolve()
            if not path.is_relative_to(self.root):
                return None
            metadata = path.stat()
            stamp = (metadata.st_ino, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)
            previous = self.cache.get(path)
            if not previous or previous[0] != stamp:
                content = path.read_bytes()
                previous = stamp,hashlib.sha256(content).hexdigest(),json.loads(content)
                self.cache[path] = previous
            if reference['sha256'] != previous[1]:
                return None
            value = previous[2]
            pointer = reference['pointer']
            if not pointer.startswith('/'):
                return None
            for part in pointer[1:].split('/'):
                key = part.replace('~1','/').replace('~0','~')
                if isinstance(value,list):
                    if not key.isdecimal():
                        return None
                    value = value[int(key)]
                else:
                    value = value[key]
            return value
        except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError):
            return None


def export_scene(index, sources):
    graph = index.graph_snapshot
    rooms = {}
    for room,entry in graph['semantic_evidence'].items():
        parent = index.get('room',room)
        for kind in ('prediction_source','view_source'):
            if sources.bound(parent,entry[kind],kind) is None:
                raise ValueError('Unbound room source')
        original = sources.read(entry['view_source'])
        if original != entry['views']:
            raise ValueError('Observation snapshot mismatch')
        views = []
        for offset,view in enumerate(original):
            identity = f'{room}:view:{offset}'
            child = index.get('observation',identity)
            if not child or sources.bound(child,entry['view_source'],'view_source') is None:
                raise ValueError('Unbound observation')
            if {'namespace':index.namespace,'kind':'room','id':room} not in child.parents:
                raise ValueError('Observation parent mismatch')
            if child.fields.get('observed_from_place')!=view['place_id'] or any(child.fields.get(field)!=view.get(field) for field in ('image','depth','timestamp_ns')):
                raise ValueError('Observation fields mismatch')
            views.append([view['place_id'],digest(view)])
        rooms[room] = {key:entry[key] for key in ('primary_type','review_state','prediction_source','view_source')}
        rooms[room]['views'] = views
    return dict(schema='evidence-index/v4.2',scope={key:getattr(index,key) for key in SCOPE},rooms=rooms,
                places=sorted(graph['places']),edges=graph['original_place_edges'])


@dataclass(frozen=True)
class Result:
    evidence: dict | None
    reason: str = ''
    shared: bool = False


class Memory:
    def __init__(self, snapshot):
        if snapshot.get('schema')!='evidence-index/v4.2':
            raise ValueError('Unsupported snapshot')
        self.scope = [snapshot['scope'][key] for key in SCOPE]
        for key,value in zip(SCOPE,self.scope):
            setattr(self,key,value)
        self.rooms = snapshot['rooms']
        adj = {place:set() for place in snapshot['places']}
        for first,second in snapshot['edges']:
            adj[first].add(second)
            adj[second].add(first)
        self.adj = {place:sorted(neighbors) for place,neighbors in adj.items()}
        self.components = {}
        for place in sorted(self.adj):
            if place not in self.components:
                self.components.update(dict.fromkeys(self.tree(place),place))
        self.by_category = defaultdict(list)
        self.members = defaultdict(list)
        self.summary = defaultdict(set)
        self.postings = defaultdict(lambda:defaultdict(list))
        self.views = {}
        for room,entry in sorted(self.rooms.items()):
            category = entry['primary_type'].casefold()
            self.by_category[category].append(room)
            for offset,(place,signature) in enumerate(entry['views']):
                identity = f'{room}:view:{offset}'
                component = self.components[place]
                self.views[identity] = room,place,signature,offset
                self.members[room].append(identity)
                self.summary[room].add(component)
                self.postings[category,component][room].append(identity)
        self.last_tree = None

    def tree(self,start):
        previous = {start:None}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for other in self.adj[current]:
                if other not in previous:
                    previous[other] = current
                    queue.append(other)
        return previous

    def route(self,start,goal):
        if not self.last_tree or self.last_tree[0]!=start:
            self.last_tree = start,self.tree(start)
        previous = self.last_tree[1]
        if goal not in previous:
            raise ValueError('Disconnected route')
        path = []
        while goal is not None:
            path.append(goal)
            goal = previous[goal]
        return path[::-1]

    def bind(self, task, position, room, identity, read):
        role = task['roles'][position]
        entry = self.rooms[room]
        prediction = read(entry['prediction_source'])
        valid_owner = lambda data:isinstance(data,dict) and data.get('scene')==self.scene_id and str(data.get('room_id'))==room
        if not valid_owner(prediction):
            return Result(None,'record_source',True)
        branch = prediction.get('fixed_view_conditional_verification')
        if not isinstance(branch,dict) or branch.get('type')!=entry['primary_type'] or entry['primary_type'].casefold()!=role['category'].casefold():
            return Result(None,'record_source',True)
        body = dict(target=['room',room],status='supported',parent=['building','observed-snapshot'],
                    basis=dict(type='historical_record',value=role['category']),purpose=role['action'],role=position,
                    record=dict(value=entry['primary_type'],state=entry['review_state'],source=entry['prediction_source']))
        if identity is not None:
            reference = entry['view_source']
            owner = read(dict(reference,pointer=reference['pointer'].rsplit('/',1)[0]))
            if not valid_owner(owner) or not isinstance(owner.get('views'),list):
                return Result(None,'view_source',True)
            bound,place,signature,offset = self.views[identity]
            if room!=bound or offset>=len(owner['views']):
                return Result(None,'view_source')
            original = owner['views'][offset]
            if not isinstance(original,dict) or digest(original)!=signature or original.get('place_id')!=place:
                return Result(None,'view_source')
            if not isinstance(original.get('image'),str) or type(original.get('timestamp_ns')) is not int:
                return Result(None,'view_source')
            body['observation'] = dict(id=identity,place=place,image=original['image'],timestamp_ns=original['timestamp_ns'],source=reference)
            body.update(goal=place,path=self.route(task['start_place'],place))
        body['variant_id'] = digest(body)[:24]
        return Result(body)

    def streams(self,task,role,policy):
        category = role['category'].casefold()
        rooms = self.by_category.get(category,())
        if not rooms:
            return {},'category_absent'
        if role['action']=='confirm':
            return {},'independent_confirmation'
        if role['action']=='history':
            return {room:(None,) for room in rooms},'record_source'
        locked = role.get('observation_id')
        if locked and (locked not in self.views or self.views[locked][0] not in rooms):
            return {},'observation_identity'
        start = task.get('start_place')
        if task.get('start_place_state')!='confirmed' or start not in self.components:
            return {},'confirmed_start'
        if locked:
            return {self.views[locked][0]:(locked,)},'unreachable'
        component = self.components[start]
        if policy in ('category','summary'):
            return {room:self.members[room] for room in rooms if self.members[room] and
                    (policy=='category' or component in self.summary[room])},'unreachable'
        return self.postings.get((category,component),{}),'unreachable'

    def search_role(self,task,position,read,policy,read_limit,bind_limit):
        streams,reason = self.streams(task,task['roles'][position],policy)
        queue = deque((room,ids,0) for room,ids in streams.items())
        audit = dict(reads=0,attempts=0,skipped=0,events=[])
        start = task.get('start_place')
        while queue:
            if audit['attempts']>=bind_limit or audit['reads']>=read_limit:
                return None,'resource_exhausted',audit
            room,ids,offset = queue.popleft()
            identity = ids[offset]
            audit['reads'] += int(identity is not None)
            if identity and self.components[self.views[identity][1]]!=self.components[start]:
                audit['events'].append([room,identity,'unreachable','filter'])
            else:
                result = self.bind(task,position,room,identity,read)
                audit['attempts'] += 1
                if result.evidence:
                    audit['events'].append([room,identity,'valid','return'])
                    return result.evidence,'',audit
                if reason!='view_source':
                    reason = result.reason
                skip = policy=='blind' or (policy not in ('retry','round_robin') and result.shared)
                audit['events'].append([room,identity,result.reason,'shared' if result.shared else 'item'])
                if skip:
                    audit['skipped'] += len(ids)-offset-1
                    continue
            if offset+1<len(ids):
                push = queue.append if policy in ('round_robin','round_scoped') else queue.appendleft
                push((room,ids,offset+1))
        return None,reason,audit

    def retrieve(self,task,read,policy='scoped',read_limit=5,bind_limit=5):
        validate(self,task)
        if policy not in POLICIES or any(type(value) is not int or value<1 for value in (read_limit,bind_limit)):
            raise ValueError('Invalid retrieval policy or bounds')
        choices,missing,trace = {},[],[]
        for position in range(len(task['roles'])):
            evidence,reason,audit = self.search_role(task,position,read,policy,read_limit,bind_limit)
            trace.append(audit)
            if evidence:
                choices['room/'+evidence['target'][1]] = evidence
            else:
                missing.append([position,reason])
        if missing:
            return Prepared(task['query_id'],'',{},missing,trace)
        request = dict(action='verify',intent='task_evidence',delivery=task['delivery'])
        if 'start_place' in task:
            request['start_place'] = task['start_place']
        compiler = ContextCompiler(self.scope,request)
        text,size = compiler.encoded(choices,'auto','bytes')
        registry = {row['path_ref']:compiler.registry[row['path_ref']] for row in json.loads(text)['results'] if 'path_ref' in row}
        return Prepared(task['query_id'],text,registry,[],trace)
