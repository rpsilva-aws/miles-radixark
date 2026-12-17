"""A failed weight update and the trainer controller's resend of it from the next alive trainer cell."""

from __future__ import annotations

import asyncio
import functools
from types import SimpleNamespace

import pytest
from tests.fast.backends.training_utils.weight_update.test_dist_weight_update_lifecycle import (
    _make_driver,
    _make_session_engines,
    _run,
    _SessionEngine,
)
from tests.fast.ray.train.conftest import make_indep_dp_info

import miles.ray.train.group as group_module
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.train.cell import TrainerCell
from miles.ray.train.group import TrainerController
from miles.ray.train_actor import WeightUpdateOutput
from miles.utils.ft_utils.health_checker import NoopHealthChecker
from miles.utils.retry_utils import NonRetryableError, retry
from miles.utils.workers.worker_handle import BaseWorkerHandle
from miles.utils.workers.worker_spec import MASTER_PORT_NAME, HostAndPort

_FRAME_UNTIL_BEGIN = ["pause_generation", "flush_cache", "begin_weight_update"]


@pytest.fixture(autouse=True)
def retry_without_waiting(monkeypatch):
    monkeypatch.setattr(group_module, "retry", functools.partial(retry, sleep_fn=lambda _: asyncio.sleep(0)))


class _TrainerWorker(BaseWorkerHandle):
    """The worker of one trainer cell: its update_weights runs the session frame of a sync on the shared engines."""

    def __init__(self, engines: list[_SessionEngine], *, bucket_fault: bool) -> None:
        self._engines = engines
        self._bucket_fault = bucket_fault
        self.kill_count = 0
        self.errors: list[BaseException] = []

    async def wait_ready(self, *, timeout: float, allow_server_uuid_change: bool = False) -> None:
        pass

    async def probe_is_dead(self) -> bool:
        return self.kill_count > 0

    async def kill_self(self) -> None:
        self.kill_count += 1

    async def update_weights(self, **kwargs) -> WeightUpdateOutput:
        driver = _make_driver(self._engines, bucket_fault=[1] if self._bucket_fault else [0])
        try:
            _run(driver, weight_version=1)
        except Exception as error:
            self.errors.append(error)
            raise
        return WeightUpdateOutput(weight_version=1, failed_cell_ids=())


def _make_cell(cell_index: int, worker: _TrainerWorker) -> TrainerCell:
    worker_info = SimpleNamespace(self_addrs={MASTER_PORT_NAME: HostAndPort(host="127.0.0.1", port=1234 + cell_index)})
    provider = SimpleNamespace(
        get_worker_infos=lambda **kwargs: [[worker_info]],
        get_handles_of_worker_infos=lambda infos: {"worker": worker},
    )
    cell = TrainerCell(
        args=SimpleNamespace(),
        role="actor",
        with_ref=False,
        cell_id=f"trainer-engine-actor-{cell_index:05d}",
        cell_index=cell_index,
        workers_hash="incarnation",
        health_checker=NoopHealthChecker(),
        provider=provider,
    )
    cell._mark_as_alive(indep_dp_info=make_indep_dp_info(cell_index=cell_index, alive_cell_indices=[0, 1]))
    return cell


def _make_controller(
    mode: str, engines: list[_SessionEngine], *, first_cell_bucket_fault: bool
) -> tuple[TrainerController, list[TrainerCell], list[_TrainerWorker]]:
    workers = [_TrainerWorker(engines, bucket_fault=first_cell_bucket_fault and index == 0) for index in range(2)]
    cells = [_make_cell(index, worker) for index, worker in enumerate(workers)]
    controller = object.__new__(TrainerController)
    controller.args = SimpleNamespace(
        colocate=False,
        update_weight_transfer_mode=mode,
        custom_weight_transfer_protocol_path=None,
        http_lora_ship="path",
        update_weights_timeout=None,
    )
    controller._cells_by_id = {cell.cell_id: cell for cell in cells}
    return controller, cells, workers


async def _update(controller: TrainerController) -> WeightUpdateOutput:
    cell_ids = ["cell-0", "cell-1"]
    info = UpdatableEngines(
        rollout_engines=[object() for _ in cell_ids],
        engine_gpu_counts=[1] * len(cell_ids),
        engine_gpu_offsets=list(range(len(cell_ids))),
        engine_cell_ids=cell_ids,
        snapshot_cell_id_to_hashes={cell_id: "workers-hash" for cell_id in cell_ids},
    )
    return await controller._update_weights_on_first_alive_cell(
        info, debug_weight_update_id="id", rollout_id=None, export_dir=None
    )


async def test_the_next_cell_meets_the_open_session_and_the_error_says_what_to_do():
    """broadcast declares sender failover: the next cell meets the open session and fails closed too."""
    log: list[tuple[int, str]] = []
    engines = _make_session_engines(log)
    controller, cells, workers = _make_controller("broadcast", engines, first_cell_bucket_fault=True)

    with pytest.raises(NonRetryableError, match="All cells failed"):
        await _update(controller)

    assert [cell.is_alive for cell in cells] == [False, False]
    assert [worker.kill_count for worker in workers] == [1, 1]
    assert "the bucket write failed" in str(workers[0].errors[0])
    assert "met a weight-update session that it did not open" in str(workers[1].errors[0])
    assert "restart the engine" in str(workers[1].errors[0])
    for engine in engines:
        assert [name for index, name in log if index == engine.index] == _FRAME_UNTIL_BEGIN * 2
        assert (engine.paused, engine.session_open, engine.version) == (True, True, "0")


async def test_a_protocol_without_sender_failover_gets_no_resend():
    """tpu-sync declares no sender failover: no second cell sends a request, and the first failure surfaces."""
    log: list[tuple[int, str]] = []
    engines = _make_session_engines(log)
    controller, cells, workers = _make_controller("tpu-sync", engines, first_cell_bucket_fault=True)

    with pytest.raises(RuntimeError, match="the bucket write failed"):
        await _update(controller)

    assert [cell.is_alive for cell in cells] == [False, True]
    assert [worker.kill_count for worker in workers] == [1, 0] and workers[1].errors == []
    for engine in engines:
        assert [name for index, name in log if index == engine.index] == _FRAME_UNTIL_BEGIN
        assert (engine.paused, engine.session_open, engine.version) == (True, True, "0")


async def test_the_next_cell_syncs_engines_the_failed_cell_left_paused_with_no_session():
    """A cell that fails before its begin leaves the engines paused with no session: the next cell syncs them."""
    log: list[tuple[int, str]] = []
    engines = _make_session_engines(log)
    engines[0].faults["flush_cache"] = 1
    controller, cells, workers = _make_controller("broadcast", engines, first_cell_bucket_fault=False)

    output = await _update(controller)

    assert output.weight_version == 1 and [cell.is_alive for cell in cells] == [False, True]
    assert [worker.kill_count for worker in workers] == [1, 0]
    assert all((engine.paused, engine.session_open, engine.version) == (False, False, "1") for engine in engines)
