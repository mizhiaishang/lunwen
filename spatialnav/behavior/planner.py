from dataclasses import asdict

from .binding import cloud_request, compact, digest, invoke, parse, require
from .engine import Event, Execution


REPAIR = '你是行为树修订器。仅输出 JSON 对象。只替换指定的未完成分支，保留已完成角色。候选中的路由是经过图验证的引用，不得创造动作或修改目标。若能使用全部候选，按给出顺序输出 {"replace":[{"role":0,"ref":"观察标识","route":"路由引用"}]}；否则输出 {"stop":true}。'


class Planner:
    def __init__(self, meter, limit, send=invoke):
        self.meter = meter
        self.limit = limit
        self.send = send
        self.calls = []

    def request(self, phase, payload, validate):
        original = payload['messages']
        messages = original
        for attempt in range(3):
            tokens = sum(self.meter.count(message['content']) for message in messages) + 16
            if tokens > self.limit:
                self.calls.append(dict(phase=phase, result='budget_insufficient', estimate=tokens))
                return None
            request = dict(payload, messages=messages)
            response = self.send(request)
            record = dict(phase=phase, estimate=tokens, attempt=attempt, request_sha256=digest(request), response=response)
            self.calls.append(record)
            try:
                result = parse(response['content'])
                validate(result)
            except (TypeError, ValueError, KeyError):
                record['result'] = 'invalid'
                extra = ' 本任务上一份输出未通过校验。检查技能、角色顺序、字段类型与引用，完整重发。'
                messages = [dict(role='system', content=original[0]['content'] + extra), original[1]]
                continue
            record['result'] = 'valid'
            return result
        return None

    def generate(self, contract, delivery):
        if contract.status != 'supported':
            return contract.program()
        return self.request('generate', cloud_request(delivery), contract.check)

    def repair(self, contract, fault, done, legs, chosen):
        offers = []
        for role in chosen:
            item = contract.bindings[role]
            require(role not in done and item.observation, 'Only pending navigation branches can change')
            offers.append(dict(role=role, ref=item.observation, route='leg:' + digest(asdict(legs[role]))[:24]))
        context = dict(done=done, failure=fault, candidates=offers, preserve=[item.role for item in contract.bindings if item.role not in chosen])
        messages = [dict(role='system', content=REPAIR), dict(role='user', content=compact(context))]
        request = dict(model='qwen3-vl-plus', messages=messages, temperature=0, enable_thinking=False,
                       response_format=dict(type='json_object'), stream=False, max_tokens=384)
        def validate_patch(output):
            require(compact(output) in (compact(dict(replace=offers)), compact(dict(stop=True))), 'Invalid patch')
        selected = self.request('repair', request, validate_patch)
        return bool(selected and 'replace' in selected)


def execute(task, reader, read, delivery, mode='independent', policy='local', event=Event(), planner=None, program=None):
    contract = reader.authorize(task, read, delivery)
    require(planner is None or program is None, 'Specify at most one planner')
    method = 'qwen3-vl-plus' if planner else 'submitted' if program is not None else 'template'
    if planner:
        program = planner.generate(contract, delivery)
    elif program is None:
        program = contract.program()
    report = dict(query_id=contract.task_id, status=contract.status, planner=method, mode=mode, policy=policy,
                  input_format=delivery['model_input']['format'], program=program, missing=contract.missing,
                  calls=planner.calls if planner else [])
    if program is None:
        return dict(report, reason='generation_rejected')
    if contract.status == 'supported':
        require(contract == reader.authorize(task, read, delivery), 'Evidence changed during planning')
    runner = Execution(contract, program, reader.adj, lambda item: reader.valid(task, read, item), mode, policy,
                       event, trace=True, advisor=planner.repair if planner else None)
    report['initial'] = runner.export()
    report['execution'] = runner.run()
    report['final'] = runner.export()
    report['results'] = [dict(role=item.role, room=item.room, historical_value=item.value, review_state=item.state,
                              observation=item.observation, goal=item.goal) for item in contract.bindings
                         if item.role in report['execution']['completed']]
    return report
