from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import torch
from utils.fid_util import isc_features_to_metric
from utils.jax_fid import resize
from utils.logging_util import log_for_0

def _gather_across_process(x):
  aux_shapes = x.shape[1:]
  _gather = jax.pmap(
    lambda _x: jax.lax.all_gather(_x, 'fid'),
    axis_name='fid'
  )
  ldc = jax.local_device_count()
  assert x.shape[0] % ldc == 0, f'x.shape: {x.shape}, ldc: {ldc}'
  x = x.reshape((ldc, -1) + aux_shapes)
  x = _gather(x) # (local_device_count, device_count, -1, H, W, C)
  x = x[0]
  return x.reshape((-1,) + aux_shapes) # (device_count * local_batch_size, H, W, C)

def cpu_resize_worker(device_samples):
    samples = device_samples
    samples = 127.5 * samples + 128.0
    samples = jnp.clip(samples, 0, 255).astype(jnp.uint8)
    
    # device get!
    samples = jax.device_get(samples)
    samples = torch.from_numpy(samples.transpose(0,1,4,2,3)).to(torch.float32)
    
    # resize
    samples_batch = samples.reshape((-1,) + samples.shape[2:]) # (local_device_count * local_batch_size, C, H, W)
    samples_batch = resize.forward(samples_batch)
    samples_batch = samples_batch.numpy().transpose(0,2,3,1)

    return samples_batch

def generate_samples_and_eval_fid(state, config, p_sample_step, run_p_sample_step, inception_net, ema=True, num_workers=4, vis_num=64, guidance=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    state: NNXstate

    return: (mu, sigma, samples_for_vis)
    """
    num_steps = np.ceil(config.fid.num_samples / config.fid.device_batch_size / jax.device_count()).astype(int)
    samples_all = [None] * num_steps

    executor = ThreadPoolExecutor(max_workers=num_workers)
    futures = []

    for step in range(num_steps):
        sample_idx = jax.process_index() * jax.local_device_count() + jnp.arange(jax.local_device_count())
        sample_idx = jax.device_count() * step + sample_idx
        log_for_0(f'Sampling step {step} / {num_steps}...')
    
        samples = run_p_sample_step(p_sample_step, state, sample_idx=sample_idx, ema=ema, guidance=guidance)

        fut = executor.submit(cpu_resize_worker, samples)
        futures.append((step, fut))

        log_for_0(f'Futures: finished {sum(1 for _, f in futures if f.done())}/{len(futures)} tasks')


    executor.shutdown(wait=True)
    for step, fut in futures:
        samples_all[step] = fut.result()
        
    samples_all = np.concatenate(samples_all, axis=0)
    assert samples_all.shape[0] >= vis_num, f'samples_all.shape: {samples_all.shape}, vis_num: {vis_num}. Insufficient for visualization.'
    
    # we compute FID before gathering
    inception_fn = inception_net["fn"]
    inception_params = inception_net["params"]
    num_local_samples = samples_all.shape[0]
    fid_bs = config.fid.inception_device_batch_size
    ldc = jax.local_device_count()
    fid_bs_local = fid_bs * ldc
    pad = int(np.ceil(num_local_samples / fid_bs_local)) * fid_bs_local - num_local_samples
    samples_all_padded = np.concatenate([samples_all, np.zeros((pad, *samples_all.shape[1:]))])
    log_for_0(f'Padded {pad} samples for FID computation, from {num_local_samples} to {pad+num_local_samples}')
    assert len(samples_all_padded) % fid_bs_local == 0
    
    fid_num_steps = len(samples_all_padded) // fid_bs_local
    l_feats = []
    unbiased_feats = []
    for i in range(fid_num_steps):
        x = samples_all_padded[i*fid_bs_local:(i+1)*fid_bs_local]
        x = x.reshape((ldc, -1) + x.shape[1:]) # (ldc, fid_bs, H, W, C)
        pred, pred_unbiased = inception_fn(inception_params, jax.lax.stop_gradient(x))
        pred = pred.reshape((-1,) + pred.shape[2:]) # (ldc * fid_bs, 1, 1, feat_dim)
        pred_unbiased = pred_unbiased.reshape((-1,) + pred_unbiased.shape[2:]) # (ldc * fid_bs, feat_dim)
        pred = pred.squeeze(axis=1).squeeze(axis=1)
        l_feats.append(pred)
        unbiased_feats.append(pred_unbiased)
        if i % 5 == 0:
            log_for_0(f"Evaluating {i} / {fid_num_steps}: {list(x.shape)}")
        
    l_feats = jnp.concatenate(l_feats, axis=0)
    unbiased_feats = jnp.concatenate(unbiased_feats, axis=0)
    np_feats = _gather_across_process(l_feats) # (global_TOTAL_num, feat_dim)
    np_unbiased_feats = _gather_across_process(unbiased_feats) # (global_TOTAL_num, feat_dim)
    assert len(np_unbiased_feats.shape) == 2, f'np_unbiased_feats.shape: {np_unbiased_feats.shape}, np_feats.shape: {np_feats.shape}'
    np_feats = jnp.concatenate([np_feats[i*(num_local_samples+pad): (i+1)*(num_local_samples+pad)-pad] for i in range(jax.process_count())], axis=0)
    np_feats = np_feats[:config.fid.num_samples]
    np_unbiased_feats = jnp.concatenate([np_unbiased_feats[i*(num_local_samples+pad): (i+1)*(num_local_samples+pad)-pad] for i in range(jax.process_count())], axis=0)
    np_unbiased_feats = np_unbiased_feats[:config.fid.num_samples]

    inc_mu, inc_sigma = isc_features_to_metric(np_unbiased_feats)

    mu = jnp.mean(np_feats, axis=0)
    sigma = jnp.cov(np_feats, rowvar=False)
    log_for_0(f'Computed mu and sigma from {np_feats.shape[0]} samples')

    mu, sigma = jax.device_get(mu), jax.device_get(sigma) # this take no time

    return mu, sigma, inc_mu, inc_sigma, (samples_all[:vis_num] * 128 + 128).astype(jnp.uint8)
