"""전날 서울 보정본은 원본을 보존하고 서로 다른 경로로 두 번까지 보완한다."""

import gzip
import json

RETRIES = 2


def variants(key):
    yield key
    if "/backfill/" in key:
        for attempt in range(1, RETRIES + 1):
            yield key.replace("/backfill/", f"/backfill-{attempt}/")


def marker(key, state):
    return f"metadata/rental_history/{key.removeprefix('seoul/rental_history/').removesuffix('.json.gz')}.{state}.json"


def lookup_keys(key):
    for candidate in variants(key):
        yield candidate
        if "/backfill" in candidate:
            yield marker(candidate, "partial")
        if "/backfill-" in candidate:
            yield marker(candidate, "failed")


def needs_retry(quality):
    # 같은 반납을 가진 중복은 한 번만 저장하면 되므로 그 자체로 재조회하지 않는다.
    return any(
        quality.get(field, 0)
        for field in ("invalid_rows", "return_conflicts", "total_changes")
    )


def write_marker(root, key, state):
    path = root / marker(key, state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"state": state}), encoding="utf8")


def retry_plan(planned, existing, output, receipts):
    """실패한 보완 요청도 한 회로 센다. 시간 부족으로 미시도한 요청은 남겨 둔다."""

    def present(key):
        return key in existing or (output / key).is_file()

    for key, read in planned:
        if "/backfill/" not in key or not present(key):
            yield key, read
            continue
        latest = key
        for candidate in variants(key):
            if present(candidate):
                latest = candidate
                path = output / candidate
                if path.is_file():
                    with gzip.open(path, "rt", encoding="utf8") as stream:
                        quality = json.load(stream)["pages"][0]["response"].get(
                            "quality", {}
                        )
                    partial = needs_retry(quality)
                else:
                    partial = marker(candidate, "partial") in existing
                if not partial:
                    break
            elif (
                marker(candidate, "failed") not in existing
                and not (receipts / marker(candidate, "failed")).is_file()
            ):
                latest = candidate
                break
        yield latest, read
