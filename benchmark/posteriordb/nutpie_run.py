"""Sample posteriordb posteriors with nutpie (NUTS and WALNUTS, diagonal and low-rank mass).

    python nutpie_run.py RESULTS_DIR MODEL_CACHE posterior [posterior ...]

NUTPIE_SAMPLERS (comma-separated names from SAMPLERS) selects the samplers to run.

For each posterior and sampler, writes RESULTS_DIR/<posterior>/nutpie/<sampler>.npz with the
unconstrained draws (chain, draw, dim) and gradient counts per draw for warmup and sampling.
The compiled BridgeStan libraries and the data files are the ones run.jl writes.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import nutpie
from nutpie import _lib
from nutpie.compile_stan import CompiledStanModel

N_CHAINS = 4
N_WARMUP = 1000
N_DRAWS = 1000

SAMPLERS = {
    "nutpie_nuts": dict(),
    "nutpie_nuts_lowrank": dict(adaptation="low_rank"),
    "nutpie_walnuts": dict(walnuts=True),
    "nutpie_walnuts_lowrank": dict(walnuts=True, adaptation="low_rank"),
}


def load_model(model_cache, results_dir, posterior):
    with open(results_dir / posterior / "data.json") as io:
        data = json.load(io)
    model_name = posterior.split("-", 1)[1]
    library_path = model_cache / model_name / f"{model_name}_model.so"
    compiled = CompiledStanModel(
        dims={}, _coords={}, code="", data=None, library=_lib.StanLibrary(str(library_path)),
        model=None, model_name=model_name,
    )
    return compiled.with_data(**data)


def run(model, sampler, options, seed):
    start = time.perf_counter()
    trace = nutpie.sample(
        model, draws=N_DRAWS, tune=N_WARMUP, chains=N_CHAINS, cores=N_CHAINS, seed=seed,
        progress_bar=False, store_unconstrained=True, save_warmup=True, **options,
    )
    elapsed = time.perf_counter() - start
    stats = trace["sample_stats"]
    warmup_stats = trace["warmup_sample_stats"]
    gradients = "n_gradients" if "n_gradients" in stats.data_vars else "n_steps"
    return dict(
        draws=np.asarray(stats["unconstrained_draw"]),
        sampling_grads=np.asarray(stats[gradients]),
        warmup_grads=np.asarray(warmup_stats[gradients]),
        divergences=np.asarray(stats["diverging"]),
        warmup_divergences=np.asarray(warmup_stats["diverging"]),
        step_size=np.asarray(stats["step_size"])[:, -1],
        depth=np.asarray(stats["depth"]),
        time=elapsed,
        irreversible=(
            np.asarray(stats["irreversible"]) if "irreversible" in stats.data_vars
            else np.zeros_like(np.asarray(stats["diverging"]))
        ),
    )


def main(results_dir, model_cache, posteriors, samplers):
    for posterior in posteriors:
        model = load_model(model_cache, results_dir, posterior)
        out = results_dir / posterior / "nutpie"
        out.mkdir(parents=True, exist_ok=True)
        for sampler in samplers:
            options = SAMPLERS[sampler]
            print(f"Running {sampler} on {posterior}", flush=True)
            try:
                result = run(model, sampler, options, seed=1)
            except RuntimeError as err:
                print(f"{sampler} failed on {posterior}: {err}", flush=True)
                continue
            np.savez(out / f"{sampler}.npz", **result)


if __name__ == "__main__":
    samplers = os.environ.get("NUTPIE_SAMPLERS", ",".join(SAMPLERS)).split(",")
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:], samplers)
