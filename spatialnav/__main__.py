import argparse
import json
import tempfile
from pathlib import Path

from .session import Session


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def arguments():
    parser = argparse.ArgumentParser(prog='python -m spatialnav')
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='Generate a synthetic scene and run the complete offline example')
    demo.add_argument('--out', type=Path, help='New directory to retain generated files')
    demo.add_argument('--supernav', type=Path)
    geometry = commands.add_parser('partition', help='Group Hydra Places using voxel projections')
    geometry.add_argument('graph', type=Path)
    geometry.add_argument('voxels', type=Path)
    geometry.add_argument('--floors', type=float, nargs='+', default=[0.0])
    geometry.add_argument('--supernav', type=Path)
    geometry.add_argument('--out', type=Path, required=True)
    semantic = commands.add_parser('classify', help='Fuse multi-view scores and review conflicting predictions')
    semantic.add_argument('scores', type=Path)
    semantic.add_argument('--images', type=Path)
    semantic.add_argument('--model', type=Path)
    semantic.add_argument('--out', type=Path, required=True)
    for name in ('index', 'query', 'bt'):
        command = commands.add_parser(name)
        command.add_argument('directory', type=Path)
        command.add_argument('--scene', required=True)
        if name == 'index':
            command.add_argument('--out', type=Path, required=True)
            continue
        command.add_argument('--start', required=True)
        command.add_argument('--categories', nargs='+', required=True)
        command.add_argument('--action', choices=['revisit', 'history', 'confirm'], default='revisit')
        command.add_argument('--identity')
        command.add_argument('--limit', type=int, default=5)
        command.add_argument('--cap', type=int)
        command.add_argument('--tokenizer', type=Path)
        command.add_argument('--mode', choices=['adaptive', 'full', 'receipt'], default='adaptive')
        command.add_argument('--verbose', action='store_true')
        if name == 'bt':
            command.add_argument('--event', default='none', choices=['none', 'closed', 'transient', 'source',
                                                                  'cancel_denied', 'postcheck'])
            command.add_argument('--role', type=int, default=0)
            command.add_argument('--offset', type=int, default=0)
            command.add_argument('--planner', choices=['template', 'qwen'], default='template')
    return parser, parser.parse_args()


def demonstrate(directory, supernav):
    from .demo import generate

    layout = generate(directory, supernav)
    session = Session(directory, 'demo')
    task = session.request('0', ['hallway', 'office'])
    reply = session.ask(task)
    result = session.report(reply)
    result.update(places=len(layout['place_to_room']), rooms=len(set(layout['place_to_room'].values())),
                  room_edges=layout['room_edges'])
    result['execution'] = session.run(task, reply)['execution']['reason']
    result['closed_edge'] = session.run(task, reply, event='closed')['execution']['reason']
    if (result['status'], result['execution'], result['closed_edge']) != ('supported', 'completed', 'completed'):
        raise RuntimeError(f'Unexpected demo outcome: {result}')
    return result


def run(args):
    if args.command == 'demo':
        if args.out is not None:
            return demonstrate(args.out, args.supernav)
        with tempfile.TemporaryDirectory() as temporary:
            return demonstrate(Path(temporary) / 'scene', args.supernav)
    if args.command in ('partition', 'classify', 'index'):
        from .demo import write_json

        if args.command == 'partition':
            from .mapping.partition import partition
            layout = partition(load(args.graph), args.voxels, args.floors, args.supernav)
            write_json(args.out, layout)
            return dict(assigned=len(layout['place_to_room']), rooms=len(set(layout['place_to_room'].values())))
        if args.command == 'classify':
            from .mapping.semantics import classify, local_reviewer
            if bool(args.model) != bool(args.images):
                raise ValueError('Specify both --model and --images')
            review = local_reviewer(args.model, args.images) if args.model else None
            candidates, views = classify(**load(args.scores), review=review)
            args.out.mkdir(parents=True, exist_ok=True)
            if any((args.out / name).exists() for name in ('candidates.json', 'views.json')):
                raise FileExistsError('Use a new directory for classification outputs')
            write_json(args.out / 'candidates.json', candidates)
            write_json(args.out / 'views.json', views)
            return dict(rooms=len(views), reviewed=sum(row['triggered'] for row in candidates))
        session = Session(args.directory, args.scene)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / 'graph.json', session.graph.to_dict())
        write_json(args.out / 'lexical.json', session.index.to_document())
        write_json(args.out / 'memory.json', session.snapshot)
        return session.scope
    session = Session(args.directory, args.scene, args.tokenizer)
    task = session.request(args.start, args.categories, args.action, args.identity)
    reply = session.ask(task, args.cap, args.limit, args.mode)
    result = session.report(reply)
    if args.verbose:
        result.update(task=task, delivery=reply)
    if args.command == 'bt':
        planner = None
        if args.planner == 'qwen':
            from .behavior.planner import Planner
            if args.tokenizer is None:
                raise ValueError('The online planner requires --tokenizer')
            planner = Planner(session.meter, 1024 if args.cap is None else args.cap)
        result['bt'] = session.run(task, reply, args.event, args.role, args.offset, planner)
    return result


def main():
    parser, args = arguments()
    try:
        print(json.dumps(run(args), ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
