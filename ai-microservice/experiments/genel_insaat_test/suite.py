"""Çalışan süreçler izole. Diskte yalnız tamamlanmış görevlerin toplu tabloları tutulur."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from main import safe as main_task
from quantity import safe as quantity_task
from tables import OUT, QTY, TASKS
from transfer import job as evaluation
from transfer import jobs


def execute(item):
    kind, t = item
    if kind == "main":
        return main_task(t)
    if kind.startswith("qty-"):
        return quantity_task((t, kind.split("-")[1]))
    return evaluation((t, kind))


def plan():
    yield from (("main", t) for t in TASKS)
    for kind in ["product", "raw", "row", "legacy"]:
        yield from (("qty-" + kind, t) for t in QTY)
    yield from ((k, t) for t, k in jobs())


def paths(item):
    k, t = item
    if k.startswith("qty-"):
        return OUT / f"qty-{t}-{k.split('-')[1]}.json"
    return OUT / f"{k}-{t}.json"


def run():
    pending = []
    for item in plan():
        file = paths(item)
        if file.exists():
            json.loads(file.read_text())
        elif "--follow" in sys.argv and item[0] in ("main", "qty-product"):
            continue
        else:
            pending.append(item)
    if not pending:
        return
    failures = []
    with ProcessPoolExecutor(8) as pool:
        futures = {pool.submit(execute, item): item for item in pending}
        for f in as_completed(futures):
            if not f.result():
                failures.append(futures[f])
    if failures:
        print("Kontrol gerekli", failures, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    run()
