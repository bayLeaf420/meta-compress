import jax
import jax.numpy as jnp
from lpips_j.lpips import LPIPS
from models.convnext import load_convnext_jax_model
from utils.logging_util import log_for_0, log_for_all
from utils.vae_util import LatentManager


def init_auxloss(latent_manager: LatentManager, config):
    if config.model.lpips:
        log_for_0("Initializing LPIPS model...")
        lpips_model = LPIPS()
        log_for_all("LPIPS model created.")
        dummy_input = jnp.zeros((1, 256, 256, 3))
        lpips_params = lpips_model.init(jax.random.PRNGKey(0), dummy_input, dummy_input)
        log_for_all("LPIPS model parameters initialized.")

    if config.model.convnext:
        log_for_0("Initializing Classification Head model (ConvNeXT)...")
        head_model, head_params = load_convnext_jax_model()
        log_for_all("Classification Head model (ConvNeXT) created.")

    @jax.jit
    def aux_fn(latent, image):
        """
        latent shape: (B, H, W, C)
        Return: lpips dist. & MSE
        """
        loss_dict = {}

        decode = latent_manager.naive_decode(latent.transpose((0, 3, 1, 2))).transpose(
            (0, 2, 3, 1)
        )
        assert decode.shape[1:] == (256, 256, 3), f"decode.shape: {decode.shape}"
        assert image.shape[1:] == (256, 256, 3), f"image.shape: {image.shape}"

        if config.model.lpips:
            lpips_dist = lpips_model.apply(lpips_params, decode, image).reshape(-1)
        else:
            lpips_dist = jnp.zeros((latent.shape[0],), dtype=jnp.float32)

        if config.model.convnext:
            class_logits_decode = head_model.apply(head_params, decode)
            class_logits_image = head_model.apply(head_params, image)
            convnext_dist = jnp.mean(
                (class_logits_decode - class_logits_image) ** 2, axis=-1
            )
        else:
            convnext_dist = jnp.zeros((latent.shape[0],), dtype=jnp.float32)

        loss_dict["loss_lpips"] = jnp.mean(lpips_dist)
        loss_dict["loss_class"] = jnp.mean(convnext_dist)

        return lpips_dist, convnext_dist, loss_dict

    aux_fn(
        jnp.ones((2, 32, 32, 4)), jnp.ones((2, 256, 256, 3))
    )  # warm up for compilation
    log_for_all("aux_fn warmed up.")

    return aux_fn
