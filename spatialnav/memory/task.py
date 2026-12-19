import json
from dataclasses import dataclass

from .evidence import compact


SCOPE = ('namespace', 'scene_id', 'graph_version', 'evidence_version')


SCHEMA = 'spatial-task/v4'


def validate(index, task):
    required = {'schema', 'query_id', 'roles', 'delivery', *SCOPE}
    if not isinstance(task, dict) or not required <= task.keys() or task.keys() - required - {'start_place', 'start_place_state'}:
        raise ValueError('Expected a scoped task with explicit roles')
    if task['schema'] != SCHEMA or task['delivery'] not in ('goal_ref', 'route_inline'):
        raise ValueError('Unsupported task or delivery')
    if any(task[name] != getattr(index, name) for name in SCOPE):
        raise ValueError('Task and index versions differ')
    for name in ('query_id', 'start_place', 'start_place_state'):
        if name in task and (not isinstance(task[name], str) or not task[name].strip()):
            raise ValueError('Invalid ' + name)
    roles = task['roles']
    if not isinstance(roles, list) or not 1 <= len(roles) <= 2:
        raise ValueError('Expected one or two required roles')
    categories = set()
    for role in roles:
        if not isinstance(role, dict) or role.keys() - {'action', 'category', 'observation_id'}:
            raise ValueError('Unknown role constraint')
        category = role.get('category')
        if not isinstance(category, str) or not category.strip() or category.casefold() in categories:
            raise ValueError('Need distinct nonempty historical categories')
        categories.add(category.casefold())
        if role.get('action') not in ('revisit', 'history', 'confirm'):
            raise ValueError('Unsupported action')
        if 'observation_id' in role and (role['action'] != 'revisit' or not isinstance(role['observation_id'], str) or not role['observation_id']):
            raise ValueError('Only a revisit may bind an observation')


@dataclass
class Prepared:
    query_id: str
    text: str
    registry: dict
    missing: list
    audit: list

    def deliver(self, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError('Expected nonnegative byte budget')
        status, text = 'supported', self.text
        if self.missing:
            status = 'unconfirmed'
            text = compact(dict(schema='task-feedback/v4', status=status, missing=self.missing))
        if len(text.encode()) > budget:
            status = 'budget_insufficient'
            text = compact(dict(schema='task-feedback/v4', status=status))
            if len(text.encode()) > budget:
                text = ''
        return dict(query_id=self.query_id, status=status, used_bytes=len(text.encode()), model_context=text,
                    delivery_status='complete' if status == 'supported' else status,
                    path_registry=self.registry if status == 'supported' else {})
