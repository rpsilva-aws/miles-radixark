import asyncio
import logging
from argparse import Namespace
from collections.abc import Coroutine, Sequence
from concurrent.futures import Future
from typing import Any

import httpx

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.utils import async_utils

logger = logging.getLogger(__name__)

# SGLang's refusal of begin_weight_update while a session is open (scheduler_components/weight_updater.py)
_SESSION_ALREADY_OPEN = "a weight-update session is already open"


class _RolloutCellUpdater:
    def __init__(self, args: Namespace, cell_id: str, api_client: SGLangApiClient) -> None:
        self._args = args
        self.cell_id = cell_id
        self._api_client = api_client
        self._error: BaseException | None = None

    @property
    def is_errored(self) -> bool:
        return self._error is not None

    def mark_errored(self, error: BaseException) -> None:
        if "weight_update" not in self._args.ft_components:
            raise error

        if self._error is not None:
            logger.warning(f"rollout cell {self.cell_id} failed again, keeping the first error", exc_info=error)
            return
        self._error = error
        logger.error(f"rollout cell {self.cell_id} can no longer be updated", exc_info=error)

    def submit_client_call(self, name: str, **kwargs: Any) -> Future[Any]:
        if self.is_errored:
            done: Future[Any] = Future()
            done.set_result(None)
            return done
        return async_utils.submit(
            self._run_guarded(name, getattr(self._api_client, name)(**kwargs))
        )  # config-access-exempt: attribute selected at runtime from name

    async def _run_guarded(self, name: str, request: Coroutine[Any, Any, Any]) -> object | None:
        try:
            return await asyncio.wait_for(request, timeout=self._args.update_weight_engine_request_timeout)
        except Exception as error:
            if name == "begin_weight_update" and _refused_for_an_open_session(error):
                # the engine's answer alone says neither where the session comes from nor what to do
                error = RuntimeError(
                    f"rollout cell {self.cell_id}: this sync met a weight-update session that it did not open. A sync "
                    "that failed after its begin, or whose trainer process died, leaves one, and its requests may "
                    "still be pending on the engine, so the session is not closed from here: restart the engine to "
                    f"sync it again (the engine answered: {error.response.text})"
                )
            self.mark_errored(error)
            return None


def _refused_for_an_open_session(error: Exception) -> bool:
    return isinstance(error, httpx.HTTPStatusError) and _SESSION_ALREADY_OPEN in error.response.text


def create_rollout_cell_updaters(
    args: Namespace, rollout_engines: Sequence[SGLangApiClient], engine_cell_ids: Sequence[str]
) -> dict[str, _RolloutCellUpdater]:
    return {
        cell_id: _RolloutCellUpdater(args=args, cell_id=cell_id, api_client=api_client)
        for api_client, cell_id in zip(rollout_engines, engine_cell_ids, strict=True)
    }
