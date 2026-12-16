"""Dataset adapters for the camera similarity evaluation framework."""

from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.datasets.hssd import HSSDDatasetAdapter
from eval_framework.datasets.intergs import InterGSDatasetAdapter
from eval_framework.datasets.synth import SynthDatasetAdapter

__all__ = [
    "BaseDatasetAdapter",
    "DatasetCapabilities",
    "SceneHandle",
    "SynthDatasetAdapter",
    "HSSDDatasetAdapter",
    "InterGSDatasetAdapter",
]
