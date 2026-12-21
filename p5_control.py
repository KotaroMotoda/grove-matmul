"""From demo/ai, run python p5_control.py. Print JSON to stdout."""
import json
import os
import platform
import subprocess
os.environ['VECLIB_MAXIMUM_THREADS']='1'
import numpy as np, time
from bench import problem
x,w,ref=problem(1000)
x,w=x.astype('f4'),w.astype('f4')
out=np.empty_like(ref,dtype='f4')
calls=[lambda: np.matmul(x,w,out=out),
       lambda: np.einsum('ik,kj->ij',x,w,out=out,optimize=False)]
ns=[[],[]]
for i in range(-4,31):
    for j in (i%2,1-i%2):
        out.fill(np.nan)
        start=time.perf_counter_ns()
        calls[j]()
        dt=time.perf_counter_ns()-start
        if not np.array_equal(out,ref): raise RuntimeError('incorrect scores')
        if i>=0: ns[j].append(dt)

try:
    model=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True,stderr=subprocess.DEVNULL).strip()
except (OSError,subprocess.CalledProcessError):
    model=platform.machine()
print(json.dumps(dict(cpu=model,python=platform.python_version(),numpy=np.__version__,
    blas=np.__config__.CONFIG['Build Dependencies']['blas']['name'],VECLIB_MAXIMUM_THREADS=1,
    trials=31,warmups=4,timer="perf_counter_ns around Python call, preallocated inputs/output",
    x_shape=x.shape,w_shape=w.shape,out_shape=out.shape,dtype=str(out.dtype),verified_each=out.size,
    results={name:dict(samples_ns=vals,median_us=float(np.median(vals)/1000)) for name,vals in zip(
    ['matmul','einsum_optimize_false'],ns)}),indent=2))
