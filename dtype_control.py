"""Matched integer and floating point matrix products. Run from demo/ai."""
import json
import os
import platform
import subprocess
from time import perf_counter_ns

for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from bench import problem


def compare_types(a, b):
    reference = a.astype('int64') @ b.astype('int64')
    arrays = [(a.astype(t, order='C'), b.astype(t, order='C'),
               np.empty(reference.shape, dtype=t)) for t in ('int32', 'float32')]
    times = [[], []]
    for i in range(-4, 31):
        for j in (i % 2, 1 - i % 2):
            x, y, out = arrays[j]
            out.fill(2**30)
            start = perf_counter_ns()
            np.matmul(x, y, out=out)
            elapsed = perf_counter_ns() - start
            if not np.array_equal(out, reference):
                raise ValueError('出力が整数の参照値と一致しません')
            if i >= 0:
                times[j].append(elapsed)
    return {str(row[2].dtype): dict(samples_ns=t,median_us=float(np.median(t)/1000))
            for row,t in zip(arrays,times)}


if __name__ == '__main__':
    a,b,_ = problem(1000)
    cpu = platform.processor()
    if platform.system() == 'Darwin':
        cpu = subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    print(json.dumps(dict(cpu=cpu, python=platform.python_version(), numpy=np.__version__,
          blas=np.__config__.CONFIG['Build Dependencies']['blas']['name'],
          thread_limit_requested=1, order='C', shapes=[a.shape,b.shape], verified_each=len(a)*8,
          warmups=4, trials=31, results=compare_types(a,b)),indent=2))
