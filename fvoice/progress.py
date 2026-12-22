"""Map a stage's measured work into a range on the job's percentage scale."""


def report_range(report, start, end):
    last = start

    def update(stage, done=None, total=None, *, percent=None, **details):
        nonlocal last
        if percent is None and total and done is not None:
            percent = 100 * done / total
        if percent is not None:
            fraction = min(100, max(0, percent)) / 100
            last = max(last, start + (end - start) * fraction)
        report(stage, done, total, percent=last, **details)

    return update
