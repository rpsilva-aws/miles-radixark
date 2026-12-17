"""A new run takes over the engines a dead trainer left paused; none generates or is listed before a completed sync."""

from __future__ import annotations

import pytest
from tests.fast.backends.training_utils.weight_update.test_dist_weight_update_lifecycle import (
    _make_driver,
    _make_session_engines,
    _run,
)
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry, track_server_cell

from miles.ray.rollout import server_cell as server_cell_module
from miles.ray.rollout.cell_state import CellAddrInfo, StatePendingWeights
from miles.ray.rollout.inference_controller import InferenceController
from miles.ray.rollout.rollout_server import RolloutServer
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.utils.context_lock import ContextLock

pytestmark = pytest.mark.usefixtures("dispose_tracked_server_cells")


class _Router:
    def __init__(self) -> None:
        self.listed: list[str] = []

    async def add_worker(self, **kwargs) -> None:
        self.listed.append(kwargs["worker_url"])

    async def remove_worker(self, **kwargs) -> None:
        self.listed.remove(kwargs["worker_url"])


@pytest.fixture
def fleet(monkeypatch):
    """Two engines a trainer killed between syncs left behind: paused, with no session open, at version 0."""
    log: list[tuple[int, str]] = []
    engines = _make_session_engines(log)
    for engine in engines:
        engine.paused = True
    by_url = {f"http://engine-{engine.index}": engine for engine in engines}
    cell_calls: list[str] = []

    async def _probe_healthy(server_url: str, api_key, timeout: float = 5.0) -> bool:
        return not by_url[server_url].paused

    async def _probe_paused(server_url: str, api_key, timeout: float = 5.0) -> bool:
        return by_url[server_url].paused

    class _CellApiClient:
        """The cell's own client: a takeover must send the engine nothing but its env report."""

        def __init__(self, server_url: str, api_key: str | None = None, admin_api_key: str | None = None) -> None:
            self.server_url = server_url

        def __getattr__(self, name: str):
            async def call(**kwargs):
                cell_calls.append(name)
                return {}

            return call

    async def _compute_addr_info(self) -> CellAddrInfo:
        return CellAddrInfo(server_url=f"http://engine-{self.meta.gpu_offset}", bootstrap_port=None, gate_url=None)

    monkeypatch.setattr(server_cell_module, "probe_server_healthy", _probe_healthy)
    monkeypatch.setattr(server_cell_module, "probe_server_paused", _probe_paused)
    monkeypatch.setattr(server_cell_module, "SGLangApiClient", _CellApiClient)
    monkeypatch.setattr(ServerCell, "_compute_addr_info", _compute_addr_info)
    return engines, cell_calls


def _make_cell(index: int, router: _Router) -> ServerCell:
    meta = ServerCellMetadata(
        model_id="default",
        worker_type="regular",
        cell_id=f"external-inference-engine-0-{index}",
        num_gpus_per_engine=1,
        gpu_offset=index,
        health_check_timeout_seconds=20,
        sglang_api_key=None,
        worker_name=f"external-inference-engine-0-{index}-0",
        needs_offload=False,
        update_weights=True,
        workers_hash=f"http://engine-{index}",
    )
    return track_server_cell(
        ServerCell(
            args=make_args(rollout_external=True),
            meta=meta,
            serving_registry=make_serving_registry(router),
            provider=None,
        )
    )


def _make_controller(cells: list[ServerCell]) -> tuple[InferenceController, RolloutServer]:
    controller = InferenceController.__new__(InferenceController)
    controller.args = make_args(colocate=False, ft_components=[])
    controller.context_lock = ContextLock("InferenceController")
    srv = RolloutServer(
        all_server_cells={cell.meta.cell_id: cell for cell in cells},
        args=controller.args,
        context_lock=controller.context_lock,
        engine_provider=None,
        serving_registry=make_serving_registry(),
    )
    controller.servers = {"default": srv}
    return controller, srv


async def test_a_new_run_takes_over_engines_a_failed_sync_left_and_lists_them_only_after_its_first_sync(fleet):
    """The engines stay paused and unlisted until the new run's first sync has written every weight."""
    engines, cell_calls = fleet
    router = _Router()
    cells = [_make_cell(engine.index, router) for engine in engines]
    controller, _srv = _make_controller(cells)
    for cell in cells:
        await cell.init()

    for cell in cells:
        await cell.tick()

    assert all(isinstance(cell._state, StatePendingWeights) for cell in cells)
    assert all(engine.paused for engine in engines)
    assert router.listed == []

    info = await controller.start_update_weights()
    assert _run(_make_driver(engines), weight_version=1) is True

    for engine in engines:
        assert (engine.paused, engine.session_open, engine.version) == (False, False, "1")
    assert router.listed == []

    await controller.end_update_weights(info.snapshot_cell_id_to_hashes, failed_cell_ids=[])

    assert router.listed == ["http://engine-0", "http://engine-1"]
    assert all(cell.is_serving for cell in cells)
    assert set(cell_calls) <= {"get_server_info"}


async def test_engines_that_a_live_driver_paused_are_taken_too_and_resumed_under_it(fleet):
    """One driver per engine is assumed: a live driver's pause is taken too, and its begin meets resumed engines."""
    engines, _cell_calls = fleet
    router = _Router()
    cells = [_make_cell(engine.index, router) for engine in engines]
    controller, _srv = _make_controller(cells)
    for cell in cells:
        await cell.init()
        await cell.tick()
    assert all(isinstance(cell._state, StatePendingWeights) for cell in cells)

    info = await controller.start_update_weights()
    assert _run(_make_driver(engines), weight_version=1) is True
    await controller.end_update_weights(info.snapshot_cell_id_to_hashes, failed_cell_ids=[])

    assert router.listed == ["http://engine-0", "http://engine-1"]
    for engine in engines:
        await engine.begin_weight_update()
    assert all((engine.paused, engine.session_open, engine.version) == (False, True, "1") for engine in engines)


async def test_a_new_run_leaves_engines_with_a_session_a_dead_trainer_left_open_unlisted(fleet):
    """The engines refuse the new begin while the dead trainer's session is open, and stay paused and unlisted."""
    engines, _cell_calls = fleet
    for engine in engines:
        engine.session_open = True
    router = _Router()
    cells = [_make_cell(engine.index, router) for engine in engines]
    controller, _srv = _make_controller(cells)
    for cell in cells:
        await cell.init()
        await cell.tick()

    await controller.start_update_weights()
    with pytest.raises(RuntimeError, match="met a weight-update session that it did not open.*restart the engine"):
        _run(_make_driver(engines), weight_version=1)
    await controller.abort_update_weights()

    assert router.listed == []
    assert all(isinstance(cell._state, StatePendingWeights) for cell in cells)
    assert all((engine.paused, engine.session_open, engine.version) == (True, True, "0") for engine in engines)
