# model download utils
# reference: https://github.com/facebookresearch/DiT/blob/main/download.py
import os
from flax.training import checkpoints


pretrained_models = {'BiFlow'}


def find_model(model_name):
    if model_name in pretrained_models:  # Find/download our pre-trained BiFlow checkpoints
        return download_model(model_name)
    else:
        assert os.path.isdir(model_name), f'Could not find checkpoint at {model_name}'
        assert os.path.isabs(model_name), f'Please provide absolute path for checkpoint at {model_name}'
        checkpoint = checkpoints.restore_checkpoint(model_name, target=None)
        return checkpoint


def download_model(model_name):
    assert model_name in pretrained_models
    local_path = f'pretrained_models/{model_name}'
    if not os.path.isdir(local_path):
        raise NotImplementedError('download checkpoint is current implemented in the ipython notebook only.')
    params = checkpoints.restore_checkpoint(os.path.abspath(local_path), target=None)
    return params


if __name__ == "__main__":
    # Download all checkpoints
    for model in pretrained_models:
        download_model(model)
    print('Done.')
