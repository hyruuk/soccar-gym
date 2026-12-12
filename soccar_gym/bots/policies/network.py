"""A multilayer perceptron as LibTorch saved it, read and run with numpy alone.

GigaLearn, the trainer of the RLBot community's C++ bots, saves a model as a
``torch::nn::Sequential`` of ``Linear``, ``LayerNorm`` and ``ReLU`` layers with
``torch::save``: a zip archive that holds one pickle, which names each layer's tensors, and
one file of 32-bit floats, which holds them all. The pickle is read here with an unpickler
that knows the five names such an archive uses and refuses every other, so that reading a
file runs none of its content.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
from threadpoolctl import ThreadpoolController

#: ``torch.nn.LayerNorm``'s default epsilon.
LAYER_NORM_EPSILON = 1e-5
_threads: ThreadpoolController | None = None


def _one_thread():
    """A context in which numpy's matrix products run on the calling thread alone. A product
    of this size is no faster on several, and OpenBLAS's threads, once woken, each spin on a
    processor for a while: a pass every few milliseconds would keep them all busy, 25 ms of
    processor time for a product that takes 0.08 ms."""
    global _threads
    if _threads is None:
        _threads = ThreadpoolController()
    return _threads.limit(limits=1, user_api="blas")


class WeightsError(ValueError):
    """A file does not hold a model this module reads."""


class _Module(dict):
    """A saved module: its tensors and its child modules, by name, in the saved order."""

    def __setstate__(self, state: dict) -> None:
        self.update(state)


def _tensor(storage: tuple[str, int], offset: int, shape: tuple[int, ...], *_) -> tuple:
    return (*storage, offset, tuple(shape))


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _tensor
        if module == "torch" and name == "FloatStorage":
            return "float32"
        if (module == "__torch__" or module.startswith("__torch__.")) and name == "Module":
            return _Module
        raise WeightsError(f"it names {module}.{name}, which a saved model does not")

    def persistent_load(self, saved: tuple) -> tuple[str, int]:
        kind, storage, key, _device, count = saved
        if kind != "storage" or storage != "float32":
            raise WeightsError("it holds tensors that are not 32-bit floats")
        return str(key), int(count)


def read_layers(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """The layers of the model saved in ``path``, in their order: each layer's weight and
    bias. A layer whose weight has two dimensions is linear; one whose weight has one is a
    layer normalisation.

    :raises WeightsError: the file is not such a model.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            root = next((name.removesuffix("data.pkl") for name in archive.namelist()
                         if name.endswith("/data.pkl")), None)
            if root is None:
                raise WeightsError(f"{path}: no model in it")
            module = _Unpickler(io.BytesIO(archive.read(root + "data.pkl"))).load()
            storages: dict[str, np.ndarray] = {}
            layers = []
            for layer in module.values() if isinstance(module, _Module) else ():
                if not isinstance(layer, _Module) or not layer:
                    continue                            # An activation has no tensor.
                arrays = []
                for name in ("weight", "bias"):
                    key, count, offset, shape = layer[name]
                    if key not in storages:
                        storages[key] = np.frombuffer(archive.read(f"{root}data/{key}"),
                                                      dtype="<f4")
                    size = int(np.prod(shape))
                    if count != storages[key].size or offset + size > count:
                        raise WeightsError(f"{path}: a tensor does not fit its storage")
                    arrays.append(storages[key][offset:offset + size].reshape(shape)
                                  .astype(np.float32))
                layers.append((arrays[0], arrays[1]))
    except WeightsError as error:
        raise WeightsError(str(error) if str(error).startswith(str(path))
                           else f"{path}: {error}") from None
    except (OSError, zipfile.BadZipFile, pickle.UnpicklingError, KeyError, TypeError,
            ValueError, EOFError, AttributeError, IndexError) as error:
        raise WeightsError(f"{path}: not a model saved by LibTorch ({error})") from None
    if not layers:
        raise WeightsError(f"{path}: no layer in it")
    return layers


class Perceptron:
    """Linear layers, each but an output layer followed by a layer normalisation and a ReLU.

    :param layers: the layers' weights and biases, as :func:`read_layers` gives them; several
        models' layers one after another make one network.
    :raises WeightsError: the layers do not chain, or are of another make.
    :ivar inputs, outputs: the sizes of what it takes and gives.
    """

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self._steps: list[tuple[str, np.ndarray, np.ndarray]] = []
        width = None
        for weight, bias in layers:
            if weight.ndim == 2:
                if width not in (None, weight.shape[1]) or bias.shape != (weight.shape[0],):
                    raise WeightsError("the model's layers do not chain")
                width = weight.shape[0]
                # Transposed once, for a row of inputs times a matrix.
                self._steps.append(("linear", np.ascontiguousarray(weight.T), bias))
            elif weight.ndim == 1 and weight.shape == bias.shape == (width,):
                self._steps.append(("norm", weight, bias))
            else:
                raise WeightsError("the model has a layer that is neither linear nor a "
                                   "layer normalisation")
        if not self._steps or self._steps[0][0] != "linear":
            raise WeightsError("the model does not start with a linear layer")
        self.inputs = self._steps[0][1].shape[0]
        self.outputs = width

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        """What the network gives for ``inputs``, one row an input, in 32-bit floats."""
        values = np.asarray(inputs, dtype=np.float32)
        with _one_thread():
            return self._pass(values)

    def _pass(self, values: np.ndarray) -> np.ndarray:
        for kind, weight, bias in self._steps:
            if kind == "linear":
                values = values @ weight + bias
            else:
                mean = values.mean(axis=-1, keepdims=True)
                centred = values - mean
                variance = np.mean(centred * centred, axis=-1, keepdims=True)
                values = centred / np.sqrt(variance + np.float32(LAYER_NORM_EPSILON))
                values = values * weight + bias
                np.maximum(values, 0.0, out=values)
        return values
