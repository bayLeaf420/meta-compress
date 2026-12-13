# Copyright 2024 The Flax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2021 The Flax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Default Hyperparameter configuration."""

import ml_collections


def get_config():
    """Get the default hyperparameter configuration."""
    config = ml_collections.ConfigDict()

    # Model
    config.model = model = ml_collections.ConfigDict()
    model.name = "InvalidModel"

    # Dataset
    config.dataset = dataset = ml_collections.ConfigDict()
    dataset.name = "YOUR_IMAGENET_LATENT_ROOT"
    dataset.also_img = True
    dataset.image_root = "YOUR_IMAGE_ROOT"
    dataset.root = "YOUR_DATASET_ROOT"
    dataset.num_workers = 4
    dataset.prefetch_factor = 2
    dataset.pin_memory = False
    dataset.cache = False
    dataset.image_size = 256
    dataset.num_classes = 1000
    dataset.vae = "pcuenq/sd-vae-ft-mse-flax"

    # Eval fid
    config.fid = fid = ml_collections.ConfigDict()
    fid.num_samples = 50000
    fid.on_use = True
    fid.device_batch_size = 8
    fid.cache_ref = "YOUR_CACHE_REF.npz"
    fid.inception_device_batch_size = 400

    # Training
    config.training = training = ml_collections.ConfigDict()
    training.optimizer = "adamw"
    training.learning_rate = 0.001
    training.lr_schedule = "const"
    training.weight_decay = 0.0
    training.adam_b1 = 0.9
    training.adam_b2 = 0.95
    training.batch_size = 256
    training.shuffle_buffer_size = 16 * 1024
    training.prefetch = 10
    training.num_epochs = 4000
    training.log_per_step = 100
    training.checkpoint_per_epoch = 200
    training.half_precision = False
    training.seed = 0  # init random seed
    training.wandb = True
    
    # Logging
    config.logging = logging = ml_collections.ConfigDict()
    logging.wandb_project = ""
    logging.wandb_entity = ""
    logging.wandb_notes = ""
    logging.wandb_tags = []
    
    # others
    config.load_from = ""
    config.load_forward_from = ""
    config.just_evaluate = False
    
    return config
