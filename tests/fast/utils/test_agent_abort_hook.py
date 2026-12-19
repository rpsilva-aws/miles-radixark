import asyncio
from types import ModuleType

from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from tests.fast.fixtures.hook_consumer_fixtures import _hook
from tests.fast.utils.abort_hook_fixtures import abort_plugin

from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.function_registry import function_registry
from miles.utils.misc import call_agent_abort_hook

__all__ = ["abort_plugin"]


class TestAgentAbortHook:
    async def test_abort_imports_the_sibling_hook_and_awaits_it_with_the_resolved_custom_config(
        self, abort_plugin: ModuleType
    ) -> None:
        """The imported sibling abort receives both parsed runtime values and its plugin schema values."""
        args = parse_fsdp_test_config(
            "--custom-agent-function-path",
            "tests.fast.utils.abort_hook_fixtures.run_agent",
            "--abort-marker",
            "37",
            "--num-rollout",
            "5",
        )

        await call_agent_abort_hook(args)

        [received] = abort_plugin.calls
        assert isinstance(received, ImmutableNamespace)
        assert received.abort_marker == 37
        assert received.num_rollout == 5
        assert received.train_backend == "fsdp"
        assert args.custom_agent_function_path.config.abort_marker == 37


def _two_agent_functions() -> ImmutableNamespace:
    return ImmutableNamespace(
        custom_agent_function_path=_hook("stop_signal.first.run"),
        rollout_dataset_agent_functions=[_hook("stop_signal.second.run")],
    )


class TestStopSignal:
    async def test_no_hook_starts_once_the_signal_is_set(self) -> None:
        """A caller that stopped waiting before the first hook started must not find a backend flushed behind it."""
        called: list[str] = []

        async def first_abort(view: ImmutableNamespace) -> None:
            called.append("first")

        async def second_abort(view: ImmutableNamespace) -> None:
            called.append("second")

        stop = asyncio.Event()
        stop.set()
        with function_registry.temporary("stop_signal.first.abort", first_abort):
            with function_registry.temporary("stop_signal.second.abort", second_abort):
                await call_agent_abort_hook(_two_agent_functions(), stop=stop)

        assert called == []

    async def test_a_signal_set_while_a_hook_runs_lets_it_finish_and_starts_no_later_hook(self) -> None:
        """The hook that runs is its caller's to cancel; the signal only keeps the hooks after it from starting."""
        called: list[str] = []
        release = asyncio.Event()

        async def first_abort(view: ImmutableNamespace) -> None:
            called.append("first started")
            await release.wait()
            called.append("first finished")

        async def second_abort(view: ImmutableNamespace) -> None:
            called.append("second")

        stop = asyncio.Event()
        with function_registry.temporary("stop_signal.first.abort", first_abort):
            with function_registry.temporary("stop_signal.second.abort", second_abort):
                call = asyncio.ensure_future(call_agent_abort_hook(_two_agent_functions(), stop=stop))
                for _ in range(50):
                    await asyncio.sleep(0)
                assert called == ["first started"]
                stop.set()
                release.set()
                await asyncio.wait_for(call, timeout=5)

        assert called == ["first started", "first finished"]

    async def test_without_a_signal_every_hook_runs_after_a_hook_that_left_a_handled_cancellation_request(
        self,
    ) -> None:
        """On Python 3.12 a TaskGroup whose child fails after its body ended leaves its own, handled request counted
        on the task: that count is not a cancellation of the caller, and the hooks after it still run."""
        called: list[str] = []

        async def first_abort(view: ImmutableNamespace) -> None:
            async def flush() -> None:
                await asyncio.sleep(0)
                raise RuntimeError("flush failed")

            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(flush())
            except Exception:
                called.append("first handled its failure")

        async def second_abort(view: ImmutableNamespace) -> None:
            called.append("second")

        with function_registry.temporary("stop_signal.first.abort", first_abort):
            with function_registry.temporary("stop_signal.second.abort", second_abort):
                await call_agent_abort_hook(_two_agent_functions())

        assert called == ["first handled its failure", "second"]
