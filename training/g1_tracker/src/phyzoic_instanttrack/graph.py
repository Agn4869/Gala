"""CUDA capture for pure inference heads; native physics stays outside graphs."""
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten, tree_map


class CapturedFunction:
    def __init__(self, function, warmup=3):
        self.function, self.warmup = function, warmup
        self.calls = 0
        self.inputs = self.spec = self.graph = self.outputs = None

    @torch.no_grad()
    def __call__(self, *args, **kwargs):
        leaves, spec = tree_flatten((args, kwargs))
        if self.inputs is None:
            self.spec = spec
            self.inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in leaves]
        elif spec != self.spec:
            raise ValueError('Captured function input structure changed.')
        for source, target in zip(leaves, self.inputs):
            if isinstance(source, torch.Tensor):
                if source.shape != target.shape or source.dtype != target.dtype or source.device != target.device:
                    raise ValueError('Captured function input tensor contract changed.')
                target.copy_(source)
            elif source != target:
                raise ValueError('Captured function static argument changed.')
        positional, keywords = tree_unflatten(self.inputs, self.spec)
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                result = self.function(*positional, **keywords)
            torch.cuda.current_stream().wait_stream(side)
            return result
        if self.graph is None:
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = self.function(*positional, **keywords)
        self.graph.replay()
        return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, self.outputs)
