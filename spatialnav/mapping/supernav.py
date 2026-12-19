import ast
import hashlib
from types import SimpleNamespace

import numpy as np

OCCUPIED = 100


SOURCE_HASHES = {
    'habitat_area_segmentation.py': '99f0faa78fb9743ae196579c9f993dfaf0d8895d577a32bf345e578de9ca7c1c',
    'floor_plan.py': 'be917776c03212d633ed56e9b119f76e835b4aeff94ea201154078608e9d290b',
}


def run_supernav(source, grid, resolution):
    for name, digest in SOURCE_HASHES.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected SuperNav upstream source hash for {name}')
    namespace = {'np': np, 'CostValues': SimpleNamespace(OCCUPIED=OCCUPIED)}
    floor = ast.parse((source / 'floor_plan.py').read_text())
    floor.body = [node for node in floor.body if isinstance(node, ast.FunctionDef)
                  and node.name in {'_disk_kernel', '_radius_cells'}]
    exec(compile(floor, str(source / 'floor_plan.py'), 'exec'), namespace)
    segmentation = ast.parse((source / 'habitat_area_segmentation.py').read_text())
    segmentation.body = [node for node in segmentation.body if not (
        isinstance(node, ast.ImportFrom) and node.module.startswith('dimos.'))]
    exec(compile(segmentation, str(source / 'habitat_area_segmentation.py'), 'exec'), namespace)
    height, width = grid.shape
    return namespace['analyze_habitat_area_segmentation'](
        SimpleNamespace(grid=grid, resolution=resolution, width=width, height=height))
