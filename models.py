"""All depth models in one place, so every script imports them from here (and this file imports
nothing from the scripts, which keeps imports one-directional).

Each class has the same interface:
  name              class attribute; also names the cache folder outputs/<name>_cache/<seq>/
  ensure_loaded()   loads weights on first use (lazy, so importing this file is cheap)
  load_image(row)   disk -> image array (not timed)
  infer(image)      image -> depth map as float32 numpy (the timed step)
  predict(row)      cached infer(load_image(row))

Output kinds: depthpro and dav2_metric_* give metric depth in meters; dav2_small gives relative
inverse depth (needs a per-frame scale + shift before it means anything).
"""
import sys
from pathlib import Path

import numpy as np
import torch

import config
from depth import depth_anything_init, depth_anything, load_bgr

def cache_dir(name, seq, precision="fp32"):
    """outputs<name>_cache/<seq> for fp32, outputs/<name>_fp16_cache/<seq> for fp16."""
    suffix ="" if precision == "fp32" else f"_{precision}"
    return config.OUTPUT_ROOT / f"{name}{suffix}_cache" / seq

class DepthPro:
    """Loads Depth Pro only if a frame is missing from the cache."""
    name = "depthpro"
    output_type = "metric"
    def __init__(self, seq, precision="fp32"):
        self.seq = seq
        self.precision=precision
        self.fx = config.intrinsics(seq)[0]
        self.cache = cache_dir(self.name, seq, precision)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None

    def _load(self):
        import torch
        import depth_pro
        from dataclasses import replace
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
        cfg = replace(DEFAULT_MONODEPTH_CONFIG_DICT,
                      checkpoint_uri=str(config.MODELS_ROOT / "ml-depth-pro" / "checkpoints" / "depth_pro.pt"))
        self.torch, self.depth_pro = torch, depth_pro
        dtype = torch.half if self.precision == "fp16" else torch.float32
        self.model, self.transform = depth_pro.create_model_and_transforms(cfg, torch.device("cuda:0"), precision=dtype)
        self.model.eval()
        print("Depth Pro loaded on", next(self.model.parameters()).device)

    def ensure_loaded(self):
        if self.model is None:
            self._load()

    def load_image(self, row):
        """Disk -> RGB array. Not part of the timed step."""
        self.ensure_loaded()
        image, _, _ = self.depth_pro.load_rgb(config.seq_dir(self.seq) / row["rgb_file"])
        return image

    def infer(self, image):
        """Loaded image -> metric depth (float32 numpy, meters). This is the step we time."""
        with self.torch.no_grad():
            pred = self.model.infer(self.transform(image),
                                    self.torch.tensor(self.fx, device="cuda:0"))["depth"]
        return pred.cpu().numpy().squeeze().astype(np.float32)

    def predict(self, row):
        """Cached version of infer(load_image(row))."""
        path = self.cache / (Path(row["rgb_file"]).stem + ".npy")
        if path.exists():
            return np.load(path).astype(np.float32)
        pred = self.infer(self.load_image(row))
        np.save(path, pred.astype(np.float16))
        return pred


class Dav2Small:
    name = "dav2_small"
    output_type = "relative"
    def __init__(self, seq, precision="fp32"):
        self.seq = seq
        self.precision = precision
        self.cache = cache_dir(self.name, seq, precision)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None

    def ensure_loaded(self):
        if self.model is None:
            self.model = depth_anything_init()

    def load_image(self, row):
        """Disk -> BGR array. Not part of the timed step."""
        return load_bgr(config.seq_dir(self.seq) / row["rgb_file"])

    def infer(self, image):
        """Loaded image -> relative inverse depth (float32 numpy). This is the step we time."""
        self.ensure_loaded()
        with torch.autocast("cuda", dtype = torch.float16, enabled=(self.precision == "fp16")):
            pred = depth_anything(self.model, image)
        return pred.astype(np.float32)

    def predict(self, row):
        """Cached version of infer(load_image(row))."""
        path = self.cache / (Path(row["rgb_file"]).stem + ".npy")
        if path.exists():
            return np.load(path).astype(np.float32)
        pred = self.infer(self.load_image(row))
        np.save(path, pred.astype(np.float16))
        return pred

class Dav2MetricS(Dav2Small):
    name = "dav2_metric_small"
    encoder = "vits"
    output_type = "metric"
    def ensure_loaded(self): 

        if self.model is None:
            sys.path.insert(0, str(config.MODELS_ROOT / "Depth-Anything-V2"/'metric_depth'))
            from depth_anything_v2.dpt import DepthAnythingV2
            DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

            model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
                'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
            }
            dataset = 'hypersim' # 'hypersim' for indoor model, 'vkitti' for outdoor model
            max_depth = 20 # 20 for indoor model, 80 for outdoor model

            self.model = DepthAnythingV2(**{**model_configs[self.encoder], 'max_depth': max_depth})
            self.model.load_state_dict(torch.load(config.MODELS_ROOT / 'Depth-Anything-V2' / 'metric_depth' / 'checkpoints' / f'depth_anything_v2_metric_{dataset}_{self.encoder}.pth', map_location='cpu'))
            self.model = self.model.to(DEVICE).eval()
class Dav2MetricL(Dav2MetricS):
    name = "dav2_metric_large"
    encoder = "vitl"


MODELS = {cls.name: cls for cls in (DepthPro, Dav2Small, Dav2MetricS, Dav2MetricL)}
METRIC_MODELS = [name for name, cls in MODELS.items() if cls.output_type == "metric"]