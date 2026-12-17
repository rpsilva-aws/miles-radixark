"""The engine runners a weight sync covers, apart from the session RPCs so that the rollout side can read it too."""


def weight_update_selector(*, speculative_algorithm: str | None, enable_mtp_training: bool) -> str:
    """Engine runners a weight sync covers. A speculative draft is synced only when the
    trainer trains its MTP layers (--enable-mtp-training); any other draft keeps its startup weights."""
    if speculative_algorithm and not enable_mtp_training:
        return "target"
    return "all"
