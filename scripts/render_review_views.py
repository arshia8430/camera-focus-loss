"""Render saved cameras using the benchmark checkout in the working directory."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main(job_path, out, batch_size):
    # This process runs from the historical checkout, so its renderer and config
    # imports match the source revision that originally scored these cameras.
    import torch
    from config import dev
    from eval_framework.config import DatasetOptions
    from eval_framework.datasets import HSSDDatasetAdapter, InterGSDatasetAdapter, SynthDatasetAdapter

    job = json.loads(job_path.read_text())
    dataset = job['dataset']
    if not torch.cuda.is_available():
        raise RuntimeError(f'{dataset} requires CUDA for replay')
    scenes = defaultdict(list)
    for key, view in job['views'].items():
        scenes[view['scene']].append((key, view['camera']))
    options = DatasetOptions(root=job['root'], mode=job['mode'], split=job['split'], scenes=list(scenes))
    adapters = {'synth': SynthDatasetAdapter, 'hssd': HSSDDatasetAdapter, 'intergs': InterGSDatasetAdapter}
    adapter = adapters[dataset](options, image_size=job['image_size'])
    ok, reason = adapter.check_available()
    if not ok:
        raise RuntimeError(reason)
    if not adapter.capabilities().live_render:
        raise RuntimeError(f'{dataset} requires its live scene assets or the saved scored views')

    for scene, views in scenes.items():
        print(f'[{dataset}/{scene}] rendering {len(views)} saved cameras', flush=True)
        handle = adapter.load_scene(scene)
        try:
            with torch.inference_mode():
                for start in range(0, len(views), batch_size):
                    batch = views[start:start + batch_size]
                    cameras = {name: np.asarray([camera[name] for _, camera in batch], dtype=np.float32)
                               for name in ('K', 'R', 't')}
                    if dataset != 'intergs':
                        cameras = {name: torch.as_tensor(values, device=dev) for name, values in cameras.items()}
                    # The review only queues cameras previously marked render-valid.
                    # Use the same scoring renderer, not its differentiable surrogate.
                    images = handle.render_rgb(cameras)
                    size = job['image_size']
                    if images.shape != (len(batch), size, size, 3) or images.dtype != np.uint8:
                        raise ValueError(f'Unexpected renderer image shape or dtype for {dataset}/{scene}')
                    for (key, _), image in zip(batch, images, strict=True):
                        Image.fromarray(image).save(out / f'{key}.png')
        finally:
            handle.release()


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
