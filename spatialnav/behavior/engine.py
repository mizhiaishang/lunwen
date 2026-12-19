from dataclasses import asdict, dataclass, replace
from xml.etree import ElementTree as xml

import py_trees as bt

from .binding import compact, digest, edge, require, route


Status = bt.common.Status


POLICIES = ('stop', 'retry', 'remaining', 'local')


@dataclass(frozen=True)
class Leg:
    role: int
    origin: str
    places: tuple
    revision: int = 0

    def depends(self, closed):
        return any(edge(left, right) in closed for left, right in zip(self.places, self.places[1:]))


def legs_for(contract, adj, mode):
    require(mode in ('independent', 'tour'), 'Unknown route mode')
    current = contract.start
    legs = []
    for item in contract.bindings:
        if mode == 'independent':
            current = contract.start
        path = item.path
        if path and current != path[0]:
            path = route(adj, current, item.goal)
        require(item.call == 'history' or path and path[0] == current and path[-1] == item.goal, 'Disconnected leg')
        legs.append(Leg(item.role, current, path))
        if path:
            current = item.goal
    return tuple(legs)


@dataclass(frozen=True)
class Event:
    kind: str = 'none'
    role: int = 0
    offset: int = 0

    def check(self, legs):
        require(self.kind in ('none', 'closed', 'transient', 'postcheck', 'source', 'cancel_denied'), 'Unsupported event')
        if self.kind == 'none':
            return
        require(type(self.role) is int and 0 <= self.role < len(legs), 'Missing event role')
        if self.kind in ('closed', 'transient', 'cancel_denied'):
            require(type(self.offset) is int and 0 <= self.offset < len(legs[self.role].places)-1, 'No edge at event position')


class Skill(bt.behaviour.Behaviour):
    def __init__(self, name, runner, leg):
        super().__init__(name=name)
        self.runner = runner
        self.leg = leg

    def update(self):
        return self.runner.act(self.name, self.leg)


class Execution:
    def __init__(self, contract, program, adj, valid, mode='independent', policy='local', event=Event(), trace=False, advisor=None):
        require(policy in POLICIES, 'Unknown recovery policy')
        contract.check(program)
        self.contract = contract
        self.adj = adj
        self.valid = valid
        self.policy = policy
        self.event = event
        self.mode = mode
        self.advisor = advisor
        self.legs = legs_for(contract, adj, mode)
        event.check(self.legs)
        self.closed = set()
        self.completed = []
        self.position = contract.start
        self.walks = [[] for item in self.legs]
        self.dispatched = set()
        self.trace = [] if trace else None
        self.fault = None
        self.patches = []
        self.reason = ''
        self.ticks = 0
        self.retries = 0
        self.root = bt.composites.Sequence(name='Task', memory=True)
        if contract.status == 'supported':
            require(bool(self.legs), 'Empty plan')
            for leg in self.legs:
                self.root.add_child(self.branch(leg))
        else:
            require(not self.legs, 'Unsupported evidence may not carry actions')
            self.root.add_child(Skill('RequestEvidence', self, None))

    def branch(self, leg):
        item = self.contract.bindings[leg.role]
        operations = ['CheckEvidence', 'ReadHistory'] if item.call == 'history' else ['CheckEvidence', 'Navigate', 'CheckAnchor']
        body = bt.composites.Sequence(name='Body', memory=True, children=[Skill(name, self, leg) for name in operations])
        return bt.composites.Selector(name='Role', memory=True, children=[Skill('AlreadyDone', self, leg), body])

    def export(self):
        envelope = xml.Element('root', BTCPP_format='4', main_tree_to_execute='Main')
        task = xml.SubElement(envelope, 'BehaviorTree', ID='Main')
        def visit(parent, node):
            if isinstance(node, Skill):
                attrs = dict(contract=self.contract.token)
                if node.leg is not None:
                    leg = node.leg
                    binding = self.contract.bindings[leg.role]
                    attrs.update(role=str(leg.role), room=binding.room, version=str(leg.revision))
                    if binding.observation:
                        attrs.update(observation=binding.observation, goal=binding.goal)
                    if node.name == 'Navigate':
                        attrs.update(path='leg:' + digest(asdict(leg))[:24])
                else:
                    attrs.update(reason=self.contract.status)
                xml.SubElement(parent, node.name, **attrs)
                return
            tag = 'Sequence' if isinstance(node, bt.composites.Sequence) else 'Fallback'
            control = xml.SubElement(parent, tag, name=node.name)
            for child in node.children:
                visit(control, child)
        visit(task, self.root)
        xml.indent(envelope)
        return dict(xml=xml.tostring(envelope, encoding='unicode'), mode=self.mode,
                    registry={'leg:' + digest(asdict(leg))[:24]: asdict(leg) for leg in self.legs if leg.places},
                    status=self.contract.status, evidence=self.contract.token)

    def log(self, action, role, **details):
        if self.trace is not None:
            self.trace.append(dict(tick=self.ticks, action=action, role=role, **details))

    def fail(self, reason):
        self.reason = reason
        return Status.FAILURE

    def act(self, name, leg):
        if name == 'RequestEvidence':
            self.log(name, None, reason=self.contract.status, missing=self.contract.missing)
            return self.fail(self.contract.status)
        index = leg.role
        item = self.contract.bindings[index]
        if name == 'AlreadyDone':
            return Status.SUCCESS if index in self.completed else Status.FAILURE
        require(index == len(self.completed) and self.legs[index] == leg, 'Stale branch or repeated role')
        if name == 'CheckEvidence':
            if self.event.kind == 'source' and index == self.event.role:
                self.fault = dict(role=index, kind='source')
                return self.fail('stale_source')
            if not self.valid(item):
                return self.fail('stale_source')
            if self.mode == 'independent' and index not in self.dispatched:
                self.position = self.contract.start
            self.dispatched.add(index)
            if leg.places:
                require(leg.origin == leg.places[0] and self.position == leg.places[self.cursor[index]], 'Stale route cursor')
                if not self.walks[index]:
                    self.walks[index].append(self.position)
            self.log(name, index, position=self.position, revision=leg.revision)
            return Status.SUCCESS
        if name == 'Navigate':
            return self.move(leg)
        require(name in ('CheckAnchor', 'ReadHistory'), 'Unknown skill')
        if name == 'CheckAnchor':
            if self.event.kind == 'postcheck' and index == self.event.role:
                self.fault = dict(role=index, kind='postcheck')
                return self.fail('unverified_arrival')
            if self.position != item.goal:
                return self.fail('wrong_place')
        if not self.valid(item):
            return self.fail('stale_source')
        self.completed.append(index)
        self.log(name, index, position=self.position, value=item.value, observation=item.observation, state=item.state)
        return Status.SUCCESS

    def move(self, leg):
        index = leg.role
        cursor = self.cursor[index]
        require(leg.places[cursor] == self.position, 'Route cursor drift')
        if cursor + 1 == len(leg.places):
            return Status.SUCCESS
        other = leg.places[cursor+1]
        link = edge(self.position, other)
        require(other in self.adj[self.position], 'Unknown edge')
        if not self.fault and self.event.kind in ('closed', 'transient', 'cancel_denied') and (index, cursor) == (self.event.role, self.event.offset):
            self.fault = dict(kind=self.event.kind, role=index, offset=cursor, position=self.position, edge=link)
            if self.event.kind != 'transient':
                self.closed.add(link)
            self.log('Blocked', index, position=self.position, edge=link)
            return self.fail('blocked')
        if link in self.closed:
            return self.fail('blocked')
        self.position = other
        self.walks[index].append(other)
        self.cursor[index] += 1
        self.log('Move', index, position=other)
        return Status.RUNNING

    def recover(self):
        if self.policy == 'stop' or self.reason != 'blocked' or self.retries:
            return False
        index = len(self.completed)
        confirmed = self.event.kind != 'cancel_denied'
        self.log('Cancel', index, acknowledged=confirmed)
        if not confirmed:
            self.reason = 'cancel_not_acknowledged'
            return False
        self.retries += 1
        if self.policy == 'retry' or not self.closed:
            self.log('Retry', index, position=self.position)
            self.reason = ''
            return True
        pending = self.legs[index:]
        affected = [leg.role for leg in pending if leg.depends(self.closed)]
        chosen = [leg.role for leg in pending] if self.policy == 'remaining' else affected
        require(index in chosen, 'Patch does not cover current failure')
        proposal = list(self.legs)
        for role in chosen:
            old = self.legs[role]
            current = self.position if role == index else old.origin
            goal = self.contract.bindings[role].goal
            path = route(self.adj, current, goal, self.closed) if goal else ()
            if goal and not path:
                self.reason = 'no_route'
                return False
            proposal[role] = Leg(role, current, path, old.revision + 1)
        if self.advisor is not None:
            decision = self.advisor(self.contract, self.fault, tuple(self.completed), tuple(proposal), tuple(chosen))
            if not decision:
                self.reason = 'patch_rejected'
                return False
        if not all(self.valid(self.contract.bindings[leg.role]) for leg in pending):
            self.reason = 'stale_source'
            return False
        replacements = {role: self.branch(proposal[role]) for role in chosen}
        for role, branch in replacements.items():
            self.root.replace_child(self.root.children[role], branch)
            self.cursor[role] = 0
        self.legs = tuple(proposal)
        patch = dict(roles=chosen, affected=affected, completed=self.completed.copy(), origin=self.position,
                     nodes=sum(sum(1 for node in branch.iterate()) for branch in replacements.values()),
                     hops=[len(self.legs[role].places)-1 for role in chosen])
        self.patches.append(patch)
        self.log('Commit', index, **patch)
        self.reason = ''
        return True

    def run(self, max_ticks=None):
        require(self.ticks == 0, 'A task session may only be run once')
        self.cursor = [0]*len(self.legs)
        limit = max_ticks if max_ticks is not None else 3*len(self.adj)+10
        require(type(limit) is int and limit > 0, 'Invalid tick limit')
        while self.ticks < limit:
            self.ticks += 1
            self.root.tick_once()
            if self.root.status == Status.RUNNING:
                continue
            if self.root.status == Status.SUCCESS:
                require(self.completed == list(range(len(self.legs))), 'Incomplete success')
                self.reason = 'completed'
                break
            if not self.recover():
                break
        else:
            self.root.stop(Status.INVALID)
            self.reason = 'timeout'
        return dict(reason=self.reason, ticks=self.ticks, completed=self.completed, retries=self.retries,
                    walks=self.walks, fault=self.fault, patches=self.patches, trace=self.trace)
