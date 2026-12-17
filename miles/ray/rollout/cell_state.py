from miles.utils.pydantic_utils import FrozenStrictBaseModel


class CellAddrInfo(FrozenStrictBaseModel):
    server_url: str
    bootstrap_port: int | None
    gate_url: str | None


class StateUninitialized(FrozenStrictBaseModel):
    pass


class StateInitializing(FrozenStrictBaseModel):
    addr_info: CellAddrInfo
    start_time: float


class StatePendingWeights(FrozenStrictBaseModel):
    addr_info: CellAddrInfo
    # the cell took an engine a failed sync left paused: no generation probe until its first weight update resumes it
    engine_paused: bool = False


class StateServing(FrozenStrictBaseModel):
    addr_info: CellAddrInfo


class StateErrored(FrozenStrictBaseModel):
    addr_info: CellAddrInfo


class StateDisposed(FrozenStrictBaseModel):
    pass


CellState = StateUninitialized | StateInitializing | StatePendingWeights | StateServing | StateErrored | StateDisposed
