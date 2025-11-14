from sklearn.utils import Bunch

config = Bunch()

# Model parameters
config.patch_size = 16
config.output_dim = 2048
config.norm_last_layer = True
config.epochs = 500
config.momentum_teacher = 0.996  # Changed from 0.9995 to 0.996 (official default for batch_size=64)
config.use_bn_in_head = False

# Temperature teacher parameters
config.warmup_teacher_temp = 0.04
config.teacher_temp = 0.04  # Changed from 0.07 to 0.04 (official default, more stable)
config.warmup_teacher_temp_epochs = 30

# Training/Optimization parameters
config.use_fp16 = True
config.weight_decay = 0.04
config.weight_decay_end = 0.4
config.clip_grad = 3.0
config.batch_size_per_gpu = 256
config.freeze_last_layer = 1
config.lr = 0.0005
config.warmup_epochs = 10
config.min_lr = 1e-6
config.optimizer = "adamw"
config.drop_path_rate = 0.1

# Multi-crop parameters
config.global_crops_scale = (0.4, 1.)
config.local_crops_number = 8
config.local_crops_scale = (0.05, 0.4)

# Misc parameters
config.data_path = r"./numpy_dataset/train_val/numpy_images"
config.output_dir = "."
config.saveckp_freq = 100
config.seed = 0
config.num_workers = 10
