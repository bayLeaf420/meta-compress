import os
from functools import partial

import jax
import jax.numpy as jnp
import torch
import torch.utils.data
from diffusers.models.vae_flax import FlaxAutoencoderKL
from flax import jax_utils
from torchvision.datasets.folder import pil_loader

from utils.data_util import LatentDist
from utils.logging_util import log_for_0


class LatentManager:

    def __init__(self, vae_identifier, decode_batch_size):
        vae, vae_params = FlaxAutoencoderKL.from_pretrained(vae_identifier)
        self.vae = vae
        self.vae_params = vae_params

        self.batch_size = decode_batch_size
        self.latent_size = 32  # only support 32 for now

        # create decode function
        self.decode_fn = self.get_decode_fn()

    def get_decode_fn(self):

        def decode_and_gather(vae_params, x):
            x = self.vae.apply(
                vae_params, x, return_dict=False, method=FlaxAutoencoderKL.decode
            )[0]
            return x

        log_for_0("Compiling vae.apply...")

        z_dummy = jnp.ones(
            (
                jax.local_device_count(),
                self.batch_size,
                4,
                self.latent_size,
                self.latent_size,
            )
        )

        p_vae_variable = jax_utils.replicate({"params": self.vae_params})
        p_decod_func = jax.pmap(decode_and_gather, axis_name="batch")

        lowered = p_decod_func.lower(p_vae_variable, z_dummy)
        compiled_decod_func = lowered.compile()
        log_for_0("Compiling VAE decoder done")

        def call_p_compiled_model_func(x, p_func, var):
            return p_func(var, x)

        call_compiled_decod_func = partial(
            call_p_compiled_model_func, p_func=compiled_decod_func, var=p_vae_variable
        )

        return call_compiled_decod_func

    def encode(self, images, rng):
        return (
            self.vae.apply(
                {"params": self.vae_params}, images, method=FlaxAutoencoderKL.encode
            ).latent_dist.sample(key=rng)
            * 0.18215
        )

    def cached_encode(self, cached_value, rng):
        # cached_value: contain mean and std
        return LatentDist(cached_value).sample(key=rng) * 0.18215

    def decode(self, latents):
        return self.decode_fn(latents / 0.18215)
    
    def naive_decode(self, latents):
        return self.vae.apply(
            {'params': self.vae_params}, latents / 0.18215, return_dict=False, method=FlaxAutoencoderKL.decode
        )[0]

class LatentDataset(torch.utils.data.Dataset):

    def __init__(self, root, use_flip=False, also_img=False, img_transform=None, image_root=None):
        if not os.path.isdir(root):
            raise FileNotFoundError(f"latent root {root} does not exist")
        self.root = root
        self.file_list = sorted(
            file for file in os.listdir(self.root) if file.endswith(".pt")
        )
        self.use_flip = use_flip
        self.also_img = also_img
        self.image_root = image_root
        if self.also_img:
            if img_transform is None:
                raise ValueError("img_transform must be provided when also_img=True")
            if not self.image_root:
                raise ValueError("image_root must be provided when also_img=True")
            if not os.path.isdir(self.image_root):
                raise FileNotFoundError(f"image root {self.image_root} does not exist")
            self.img_transform = img_transform
        if use_flip:
            raise ValueError('If you want flip, you should re-cache. The current cache does not support flip')

    def __len__(self):
        return len(self.file_list)

    def __repr__(self) -> str:
        # copied from some random pytorch code
        head = 'Dataset ' + self.__class__.__name__
        body = [f'Number of datapoints: {self.__len__()}']
        if self.root is not None:
            body.append(f'Root location: {self.root}')
        body.append(f'Use flip: {self.use_flip}')
        lines = [head] + [' ' * 4 + line for line in body]
        return '\n'.join(lines)

    def __getitem__(self, idx):
        file_path = os.path.join(self.root, self.file_list[idx])
        data = torch.load(file_path)
        
        img = None
        if self.also_img:
            basename = self.file_list[idx]
            basefolder = basename.split('_')[0]
            image_path = os.path.join(self.image_root, basefolder, basename.replace('.pt', '.JPEG'))
            img = self.img_transform(pil_loader(image_path)) 

        ret = None
        do_flip = (torch.rand(1).item() >= 0.5 and self.use_flip)

        if do_flip:
            ret = (data['flipped'].permute(2, 0, 1), data['label'])
        else:
            ret = (data["image"].permute(2, 0, 1), data["label"])

        if self.also_img and img is not None:
            aux_img = img if not do_flip else img.flip(dims=(-1,))
            ret += (aux_img,)

        return ret
