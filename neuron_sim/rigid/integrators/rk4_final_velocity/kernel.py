"""Final RK4 velocity update on caller-resident SBUF tiles."""


def emit(cx, qvel, delta_qvel):
    """Add the already weighted increment to step-start qvel, returning a fresh tile."""
    if qvel.shape[0] != 1 or delta_qvel.shape != qvel.shape:
        raise ValueError("expected matching single-row velocity tiles")
    result = cx.temp(*qvel.shape)
    if qvel.shape[1]:
        cx.issue("add", result, qvel, delta_qvel)
    return result
