import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .evidence import compact, digest
from .task import validate


TOKENIZER = 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'


def visible(task):
    return {key:task[key] for key in ('start_place','start_place_state','roles') if key in task}


def project(task,reply):
    payload = json.loads(reply['model_context'])
    if reply['status']!='supported':
        return payload
    if task['delivery']!='goal_ref':
        raise ValueError('Inline routes cannot be removed')
    items = []
    for row in payload['results']:
        minimal = dict(role=row['role'],purpose=row['purpose'],target=row['target'],
                       record={key:row['record'][key] for key in ('value','state')})
        if row['purpose']=='revisit':
            minimal.update(observation={'id':row['observation']['id']},goal=row['goal'],path_ref=row['path_ref'])
        items.append(minimal)
    return dict(schema='task-receipt/v4.2',status='supported',results=items,
                ticket=digest([task,reply['model_context'],reply['path_registry']]))


class Budget:
    def __init__(self,tokenizer_path,system):
        from tokenizers import Tokenizer
        raw = Path(tokenizer_path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=TOKENIZER:
            raise ValueError('Unexpected tokenizer fingerprint')
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.system = system
        self.overhead = self.count(system)+16

    @lru_cache(maxsize=12000)
    def count(self,text):
        return len(self.tokenizer.encode(text,add_special_tokens=False).ids)

    def messages(self,task,memory):
        message = compact(dict(task=visible(task),memory=memory))
        return [dict(role='system',content=self.system),dict(role='user',content=message)],self.overhead+self.count(message)

    def options(self,task,reply):
        if not reply['model_context'] or reply['status']=='budget_insufficient':
            return {}
        forms = {'full':json.loads(reply['model_context'])}
        if reply['status']=='supported' and task['delivery']=='goal_ref':
            forms['receipt'] = project(task,reply)
        return {mode:self.messages(task,memory) for mode,memory in forms.items()}

    def select(self,options,limit,mode='adaptive'):
        if type(limit) is not int or limit<0 or mode not in ('adaptive','full','receipt'):
            raise ValueError('Invalid complete-input budget or mode')
        order = ('full','receipt') if mode=='adaptive' else (mode,)
        if mode=='receipt' and 'receipt' not in options:
            order = ('full',)
        for name in order:
            if name in options:
                messages,tokens = options[name]
                if tokens<=limit:
                    return dict(format=name,estimated_prompt_tokens=tokens,messages=messages)
        return dict(format='none',estimated_prompt_tokens=0,messages=[])


def query(memory,task,read,meter,limit=1024,policy='scoped',read_limit=5,bind_limit=5,mode='adaptive'):
    prepared = memory.retrieve(task,read,policy,read_limit,bind_limit)
    reply = prepared.deliver(4096)
    outgoing = meter.select(meter.options(task,reply),limit,mode)
    success = reply['status']=='supported' and bool(outgoing['messages'])
    status = reply['status'] if outgoing['messages'] else 'budget_insufficient'
    if status=='unconfirmed' and any(reason=='resource_exhausted' for position,reason in prepared.missing):
        status = 'resource_exhausted'
    return dict(query_id=task['query_id'],status=status,model_input=outgoing,
                service=dict(evidence=reply if success else None,audit=prepared.audit,missing=prepared.missing,
                             policy=policy,read_limit=read_limit,bind_limit=bind_limit))


def resolve(memory,task,read,delivery):
    validate(memory,task)
    if delivery.get('status')!='supported' or delivery.get('query_id')!=task['query_id']:
        raise ValueError('No supported delivery for this task')
    service = delivery['service']
    current = memory.retrieve(task,read,service['policy'],service['read_limit'],service['bind_limit']).deliver(4096)
    if current['status']!='supported' or current!=service['evidence']:
        raise ValueError('Stale evidence or changed route')
    outgoing = delivery['model_input']
    if outgoing['format'] not in ('receipt','full'):
        raise ValueError('Invalid evidence format')
    expected = project(task,current) if outgoing['format']=='receipt' else json.loads(current['model_context'])
    if outgoing['messages'][1]!=dict(role='user',content=compact(dict(task=visible(task),memory=expected))):
        raise ValueError('Input is not bound to the evidence')
    return current
