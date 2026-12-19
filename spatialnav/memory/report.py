import json


def summary(delivery):
    service = delivery['service']
    output = delivery['model_input']
    record = dict(status=delivery['status'],format=output['format'],tokens=output['estimated_prompt_tokens'],
                  missing=service['missing'],checks=[role['attempts'] for role in service['audit']],results=[])
    if delivery['status']=='supported':
        evidence = service['evidence']
        for row in json.loads(evidence['model_context'])['results']:
            entry = dict(role=row['role'],purpose=row['purpose'],room=row['target'][1],category=row['record']['value'])
            if 'observation' in row:
                route = evidence['path_registry'][row['path_ref']]['places']
                entry.update(observation=row['observation']['id'],goal=row['goal'],hops=len(route)-1,path=route)
            record['results'].append(entry)
    return record
