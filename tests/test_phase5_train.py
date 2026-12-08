"""Two-process data-parallel training (the Phase 5 path) on CPU with the gloo backend."""
import json
import os
import socket

import pytest

torch = pytest.importorskip("torch")
mp = pytest.importorskip("torch.multiprocessing")

from test_os1 import _toy_data, toy_model_dir  # noqa: E402,F401  (fixture reused)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(rank: int, world: int, port: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world), RANK=str(rank),
                      LOCAL_RANK=str(rank))


def _sync_worker(rank, world, port, out_dir):
    import torch.distributed as dist

    from os1.train import _sync_grads

    _env(rank, world, port)
    dist.init_process_group("gloo")
    a, b = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(2, 2))
    a.grad = torch.full((3,), float(rank + 1))  # rank 0: 1, rank 1: 2 -> mean 1.5
    b.grad = None if rank == 0 else torch.full((2, 2), 4.0)  # missing on rank 0 counts as zeros -> mean 2
    _sync_grads([a, b], world)
    with open(os.path.join(out_dir, f"r{rank}.json"), "w") as f:
        json.dump({"a": a.grad.tolist(), "b": b.grad.tolist()}, f)
    dist.destroy_process_group()


def test_sync_grads_averages_and_fills_missing(tmp_path):
    mp.spawn(_sync_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    for r in (0, 1):
        got = json.load(open(tmp_path / f"r{r}.json"))
        assert got["a"] == [1.5, 1.5, 1.5] and got["b"] == [[2.0, 2.0], [2.0, 2.0]]


def _train_worker(rank, world, port, cfg_kwargs, out_dir):
    from os1.train import TrainConfig, train

    _env(rank, world, port)
    hist = train(TrainConfig(**cfg_kwargs))
    if rank == 0:
        json.dump(hist, open(os.path.join(out_dir, "hist.json"), "w"))


def test_two_process_training_runs_and_learns(toy_model_dir, tmp_path):  # noqa: F811
    _toy_data(tmp_path)
    cfg = dict(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["toy", "toy2"], out=str(tmp_path / "run"),
               max_per_dataset=0, epochs=12, lr=1e-2, accum=4, log_every=6, save_every=0, device="cpu",
               lora_r=8, lora_alpha=16, lora_dropout=0.0)
    mp.spawn(_train_worker, args=(2, _free_port(), cfg, str(tmp_path)), nprocs=2, join=True)
    hist = json.load(open(tmp_path / "hist.json"))
    assert hist[-1]["loss"] < hist[0]["loss"] * 0.6, hist
    h = json.load(open(tmp_path / "run" / "history.json"))
    assert h["processes"] == 2 and h["items_trained"] == h["items_planned"] == 144
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()


def test_two_process_time_box_stops_both_processes_together(toy_model_dir, tmp_path):  # noqa: F811
    _toy_data(tmp_path)
    cfg = dict(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["toy", "toy2"], out=str(tmp_path / "run"),
               max_per_dataset=0, epochs=12, lr=1e-2, accum=4, log_every=6, save_every=0, device="cpu",
               lora_r=8, lora_alpha=16, lora_dropout=0.0, max_minutes=0.0002)
    mp.spawn(_train_worker, args=(2, _free_port(), cfg, str(tmp_path)), nprocs=2, join=True)  # no deadlock
    h = json.load(open(tmp_path / "run" / "history.json"))
    assert h["items_trained"] < h["items_planned"]
