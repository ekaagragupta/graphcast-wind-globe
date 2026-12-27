from pathlib import Path
import haiku as hk
import jax
import xarray as xr

from weathernext.utils import autoregressive
from weathernext.utils import casting
from weathernext.utils import checkpoint
from weathernext.utils import normalization
from weathernext.weathernext1_graph import graphcast

DATA_DIR = Path("data")

def load_checkpoint(data_dir: Path = DATA_DIR):
    """Load GraphCast_small params, model_config, and task_config from local disk."""
    matches = list(data_dir.glob("*GraphCast_small*.npz"))
    if not matches:
        raise FileNotFoundError(f"No GraphCast_small .npz file found in {data_dir}")
    ckpt_path = matches[0]
    print(f"Loading checkpoint: {ckpt_path.name}")

    with open(ckpt_path, "rb") as f:
        ckpt = checkpoint.load(f, graphcast.CheckPoint)

    return ckpt.params, ckpt.model_config, ckpt.task_config

def load_stats(data_dir: Path = DATA_DIR):
    """Load the 3 normalization NetCDF files."""
    diffs = xr.load_dataset(data_dir / "diffs_stddev_by_level.nc").compute()
    mean = xr.load_dataset(data_dir / "mean_by_level.nc").compute()
    stddev = xr.load_dataset(data_dir / "stddev_by_level.nc").compute()
    return diffs, mean, stddev

def construct_wrapped_graphcast(model_config, task_config, diffs, mean, stddev):
    predictor= graphcast.GraphCast(model_config,task_config)
    predictor = casting.Bfloat16Cast(predictor)
    predictor = normalization.InputsAndResiduals(
        predictor,
        diffs_stddev_by_level=diffs,
        mean_by_level=mean,
        stddev_by_level=stddev,
    )
    predictor = autoregressive.Predictor(predictor, gradient_checkpointing=True)
    return predictor

def build_predictor(data_dir: Path = DATA_DIR):
    """Return (jit_predict_fn, params, task_config) ready for rollout."""
    params, model_config, task_config = load_checkpoint(data_dir)
    diffs, mean, stddev = load_stats(data_dir)

    def _run_forward(inputs, targets_template, forcings):
        predictor = construct_wrapped_graphcast(
            model_config, task_config, diffs, mean, stddev
        )
        return predictor(inputs, targets_template=targets_template, forcings=forcings)

    # Transform Haiku module into a pure JAX function and JIT-compile it
    forward_transformed = hk.transform(_run_forward)

    def run_forward_jitted(rng, inputs, targets_template, forcings):
        return forward_transformed.apply(
            params, rng, inputs, targets_template, forcings
        )

    return jax.jit(run_forward_jitted), params, task_config

