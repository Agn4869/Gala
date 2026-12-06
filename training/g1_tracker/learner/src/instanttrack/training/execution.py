"""Execution choices for the same learner update."""

import torch


def compiler(args):
    if args.no_compile:
        return lambda function: function
    if args.cudagraphs:
        return lambda function: torch.compile(function, mode="reduce-overhead")
    return torch.compile


class Graphed:
    """Run ``fn`` eagerly (on a side stream) for the first ``warmup`` calls, capture it as a CUDA graph on the
    next call, then replay. Each call performs exactly one update; outputs are cloned out of the graph pool.
    """

    def __init__(self, fn, replay, warmup: int = 3):
        self.replay = replay
        self.fn, self.warmup, self.calls, self.graph, self.out = fn, warmup, 0, None, None

    def __call__(self):
        self.calls += 1
        # A resumed/short run refills replay before its sampling bounds become
        # static. Keep updating eagerly until then rather than capturing early.
        if self.calls <= self.warmup or self.replay.size < self.replay.T:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            assert (
                self.replay.size == self.replay.T
            ), "capture after the replay buffer is full (static sampling bounds)"
            print(f"[cuda-graph] capturing {self.fn.__qualname__}", flush=True)
            torch.cuda.synchronize()
            # 回放指针保存在设备张量中。等缓冲区满后再捕获，采样界限才不会过期。
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn()
        self.graph.replay()
        return tuple(x.clone() for x in self.out)
