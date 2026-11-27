"""Optional ahead-of-time evaluation for finite-feature LightGBM references."""
import ctypes
import hashlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def tree_expression(node):
    if 'leaf_value' in node:
        return float(node['leaf_value']).hex()
    if node['decision_type'] != '<=' or node['missing_type'] not in ('None', 'NaN'):
        raise ValueError('Unsupported LightGBM split for compiled evaluation')
    feature = int(node['split_feature'])
    threshold = float(node['threshold']).hex()
    left, right = (tree_expression(node[side + '_child']) for side in ('left', 'right'))
    return f'(x[{feature}] <= {threshold} ? {left} : {right})'


def compile_trees(spec, cache):
    """Compile numeric tree splits and preserve native leaf summation order."""
    tree_sum = '\n'.join('sum += ' + tree_expression(tree['tree_structure']) + ';'
                         for tree in spec['tree_info'])
    if spec.get('average_output') or int(spec['num_tree_per_iteration']) != 1:
        raise ValueError('Unsupported LightGBM booster output for compiled evaluation')
    width = int(spec['max_feature_idx']) + 1
    source = (
        'void scores(const float *input, double *output, long count) {\n'
        '  for (long i = 0; i < count; i++) {\n'
        f'    const float *x = input + i * {width};\n'
        '    double sum = 0.0;\n'
        + tree_sum + '\n    output[i] = sum;\n  }\n}\n'
    )
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.encode()).hexdigest()
    library = cache / (digest + ('.dylib' if sys.platform == 'darwin' else '.so'))
    if not library.exists():
        compiler = shutil.which('clang') or shutil.which('cc')
        if compiler is None:
            raise FileNotFoundError('No native C compiler installed')
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            folder = Path(directory)
            code = folder / 'score.c'
            result = folder / library.name
            code.write_text(source)
            shared = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            subprocess.run([compiler, shared, '-fPIC', '-O3', '-ffp-contract=off',
                            str(code), '-o', str(result)], check=True, capture_output=True)
            result.replace(library)
    evaluate = ctypes.CDLL(str(library)).scores
    evaluate.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)
    evaluate.restype = None

    def predict(x, pool=None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.shape[1] != width:
            raise ValueError('Unexpected number of tree features')
        output = np.empty(len(x), dtype=np.float64)
        if pool is None or len(x) < 2048:
            evaluate(x.ctypes.data, output.ctypes.data, len(x))
        else:
            half = len(x) // 2
            left = pool.submit(evaluate, x.ctypes.data, output.ctypes.data, half)
            evaluate(x[half:].ctypes.data, output[half:].ctypes.data, len(x) - half)
            left.result()
        return output

    return predict


def compile_references(trees, cache):
    """Fall back to LightGBM if the accelerator is unavailable or differs."""
    if not trees:
        return {}
    pool = ThreadPoolExecutor(max_workers=1)
    predictors, verified = {}, {}
    for name, model in trees:
        try:
            compiled = compile_trees(model.dump_model(), cache)
            # Real scored batches are also checked below before the accelerator is used.
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print('Native LightGBM fallback', name, str(error), flush=True)
            compiled = None

        def predict(x, model=model, compiled=compiled, name=name):
            if compiled is None or not np.isfinite(x).all():
                return model.predict(x, raw_score=True, num_threads=2)
            if name not in verified:
                native = model.predict(x, raw_score=True, num_threads=2)
                scored = compiled(x, pool)
                verified[name] = np.array_equal(native, scored)
                if not verified[name]:
                    print('Compiled prediction differed. Using LightGBM for', name, flush=True)
                return native
            if not verified[name]:
                return model.predict(x, raw_score=True, num_threads=2)
            return compiled(x, pool)

        predictors[name] = predict
    return predictors
