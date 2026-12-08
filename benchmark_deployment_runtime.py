"""Runtime benchmark of the deployed model (Section V-C, Table X(b)).

One model is trained jointly on the four vehicles (pre-taper and post-taper LightGBM
power models plus the 300-tree RF taper-onset regressor). Each charging segment is one
inference: predict the taper onset, reconstruct the SOC-indexed power profile, and
integrate the duration over 1% SOC steps.

Two stages:
  1) train (default): fit the models and save them with joblib.
  2) --infer (subprocess, cold start, single CPU thread): measure model loading time,
     resident memory and per-segment inference latency.

Output: deployment_runtime.csv. Memory is read from /proc on Linux and with psutil
on other systems (macOS).
    python benchmark_deployment_runtime.py
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time

MIB = 1024 * 1024


def _rss_mib() -> float:
    """Current resident memory: /proc on Linux, psutil elsewhere."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS'):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss / MIB
    except ImportError:
        return float('nan')


def _peak_rss_mib() -> float:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in KiB on Linux
    return peak / MIB if platform.system() == 'Darwin' else peak / 1024.0


def _cpu_desc() -> str:
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    if platform.system() == 'Darwin':
        try:
            return subprocess.check_output(
                ['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        except Exception:
            pass
    return f'{platform.machine()} ({platform.processor() or "unknown"})'


def train(model_path: str, meta_path: str) -> dict:
    import joblib

    from measure_deployment_footprint import fit_fleet_model

    m0, m1, rf, norm, meta = fit_fleet_model()

    # save the native LightGBM Booster, which is all that deployment needs
    bundle = dict(m0=m0.model.booster_, m1=m1.model.booster_, rf=rf, norm=norm)
    joblib.dump(bundle, model_path, compress=0)
    joblib.dump(bundle, model_path + '.gz', compress=('gzip', 6))
    meta[~meta['is_phantom']].to_csv(meta_path, index=False)
    return {'model_MiB': os.path.getsize(model_path) / MIB,
            'model_gz_MiB': os.path.getsize(model_path + '.gz') / MIB,
            'n_eval_segments': int((~meta['is_phantom']).sum())}


def infer(model_path: str, meta_path: str, out_path: str,
          n_passes: int = 3) -> None:
    rss0 = _rss_mib()
    import joblib
    import numpy as np
    import pandas as pd
    from chargepred import taper
    rss_imports = _rss_mib()

    t0 = time.perf_counter()
    bundle = joblib.load(model_path)
    load_ms = (time.perf_counter() - t0) * 1e3
    class _B:
        def __init__(self, b):
            self._b = b

        def predict(self, X):
            return self._b.predict(np.asarray(X), num_threads=1)

    m0, m1 = _B(bundle['m0']), _B(bundle['m1'])
    rf, norm = bundle['rf'], bundle['norm']
    rf.set_params(n_jobs=1)  # single thread, close to the worst case on embedded hardware
    rss_loaded = _rss_mib()

    meta = pd.read_csv(meta_path)
    rows = list(meta.itertuples(index=False))

    from chargepred import config
    from chargepred.aging import split_features
    feats = split_features(config.TAPER_AGING)

    def one(m) -> float:
        x = np.array([[getattr(m, f) for f in feats]], float)
        ts = taper._clip(m, rf.predict(x)[0])
        return taper._integrate(m, ts, m0, m1, norm)

    for m in rows[:10]:  # warm-up runs
        one(m)

    lat = []
    for _ in range(n_passes):
        for m in rows:
            t = time.perf_counter()
            one(m)
            lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat)

    json.dump({
        'cpu': _cpu_desc(), 'n_cores': os.cpu_count(),
        'os': f'{platform.system()} {platform.machine()}',
        'python': platform.python_version(),
        'rss_baseline_MiB': rss0, 'rss_imports_MiB': rss_imports,
        'rss_loaded_MiB': rss_loaded, 'peak_rss_MiB': _peak_rss_mib(),
        'model_ram_MiB': rss_loaded - rss_imports, 'load_ms': load_ms,
        'n_segments': len(rows), 'n_inferences': int(lat.size),
        'lat_mean_ms': float(lat.mean()), 'lat_median_ms': float(np.median(lat)),
        'lat_p95_ms': float(np.percentile(lat, 95)), 'lat_max_ms': float(lat.max()),
    }, open(out_path, 'w'), indent=2)


def main() -> None:
    import pandas as pd
    here = os.path.dirname(os.path.abspath(__file__)) or '.'
    os.chdir(here)
    model_path, meta_path, out_path = ('deploy_bundle.joblib',
                                       'deploy_eval_meta.csv',
                                       'deploy_runtime.json')
    print('Training the fleet-shared model...', flush=True)
    sizes = train(model_path, meta_path)
    print(f"Model size: {sizes['model_MiB']:.2f} MiB (gzip "
          f"{sizes['model_gz_MiB']:.2f} MiB), evaluation segments "
          f"{sizes['n_eval_segments']}", flush=True)

    print('Measuring cold-start inference in a subprocess (single thread)...', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--infer',
                        model_path, meta_path, out_path], env=env)
    if r.returncode != 0:
        sys.exit(r.returncode)
    res = json.load(open(out_path))
    res.update({f'file_{k}': round(v, 3) if isinstance(v, float) else v
                for k, v in sizes.items()})
    pd.DataFrame([res]).to_csv('deployment_runtime.csv', index=False,
                               encoding='utf-8-sig')
    print(json.dumps(res, indent=2, ensure_ascii=False))
    for f in (model_path, model_path + '.gz', meta_path):
        try:
            os.remove(f)
        except OSError:
            pass


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--infer':
        infer(*sys.argv[2:5])
    else:
        main()
