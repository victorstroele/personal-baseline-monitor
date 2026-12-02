"""Export the LifeSnaps 5-minute HRV ("Heart Rate Variability Details") from the MongoDB dump to CSV.

The LifeSnaps CSV release has only Fitbit's nightly RMSSD summary. The 5-minute windows (44 users in the
data descriptor) are in ``mongo_rais_anonymized/fitbit.bson``. This tool streams that dump without a
MongoDB server and writes ``lifesnaps_hrv_details.csv`` with one row per window, which
``pbdata.lifesnaps`` then reads.

Usage (from the repository root)::

    python3 scripts/export_lifesnaps_hrv.py --bson DATA_DIR/lifesnaps/<...>/fitbit.bson --inspect
    python3 scripts/export_lifesnaps_hrv.py --bson DATA_DIR/lifesnaps/<...>/fitbit.bson \
        --out DATA_DIR/lifesnaps/lifesnaps_hrv_details.csv

``--inspect`` prints the first matching documents and the document types seen in the first part of the
dump. If no document matches, the full list of types with counts is printed at the end of the export so
the right type name can be passed with ``--type``.

pymongo's ``bson`` package is used when installed. Otherwise a small built-in reader handles the BSON
element types that appear in a Fitbit export (double, string, document, array, binary, ObjectId, bool,
UTC datetime, null, int32, timestamp, int64, decimal128).
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import gzip
import struct
import sys
from collections import Counter
from pathlib import Path

# ASSUMPTION: the dump file is `fitbit.bson`, possibly gzip-compressed (`fitbit.bson.gz`). If it comes
# inside another archive, extract it first.
# ASSUMPTION: each document looks like the ones queried in the LifeSnaps-EDA notebooks:
# {"_id": ..., "id": ObjectId(user), "type": "<Fitbit type>", "data": {...}}.
# ASSUMPTION: the 5-minute HRV type is called "Heart Rate Variability Details" (name of the Fitbit export
# file); the daily summary used in the CSV release is "Daily Heart Rate Variability Summary".
DEFAULT_TYPE = "Heart Rate Variability Details"
# ASSUMPTION: the `data` object of a window has the Fitbit export fields timestamp, rmssd, coverage,
# low_frequency, high_frequency (timestamp in local time, as the data descriptor states).
EXPECTED_FIELDS = ["timestamp", "rmssd", "coverage", "low_frequency", "high_frequency"]

_EPOCH = _dt.datetime(1970, 1, 1)


class BSONFormatError(RuntimeError):
    pass


def _open(path: Path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def iter_raw_documents(path):
    """Yield the raw bytes of each top-level BSON document of a mongodump file."""
    with _open(Path(path)) as fh:
        while True:
            head = fh.read(4)
            if not head:
                return
            if len(head) < 4:
                raise BSONFormatError(f"{path}: truncated document length")
            (n,) = struct.unpack("<i", head)
            if n < 5:
                raise BSONFormatError(f"{path}: invalid document length {n}")
            body = fh.read(n - 4)
            if len(body) != n - 4:
                raise BSONFormatError(f"{path}: truncated document")
            yield head + body


def _cstring(buf, i):
    j = buf.index(b"\x00", i)
    return buf[i:j].decode("utf-8", errors="replace"), j + 1


def _decode_doc(buf, i, as_list=False):
    (n,) = struct.unpack_from("<i", buf, i)
    end = i + n - 1
    i += 4
    out = [] if as_list else {}
    while i < end:
        t = buf[i]
        i += 1
        key, i = _cstring(buf, i)
        if t == 0x01:
            (v,) = struct.unpack_from("<d", buf, i); i += 8
        elif t == 0x02:
            (ln,) = struct.unpack_from("<i", buf, i)
            v = buf[i + 4:i + 4 + ln - 1].decode("utf-8", errors="replace"); i += 4 + ln
        elif t in (0x03, 0x04):
            (ln,) = struct.unpack_from("<i", buf, i)
            v = _decode_doc(buf, i, as_list=(t == 0x04)); i += ln
        elif t == 0x05:
            (ln,) = struct.unpack_from("<i", buf, i)
            v = bytes(buf[i + 5:i + 5 + ln]); i += 5 + ln
        elif t == 0x07:
            v = bytes(buf[i:i + 12]).hex(); i += 12
        elif t == 0x08:
            v = buf[i] != 0; i += 1
        elif t == 0x09:
            (ms,) = struct.unpack_from("<q", buf, i); i += 8
            v = _EPOCH + _dt.timedelta(milliseconds=ms)
        elif t in (0x0A, 0x06, 0xFF, 0x7F):
            v = None
        elif t == 0x10:
            (v,) = struct.unpack_from("<i", buf, i); i += 4
        elif t == 0x11:
            (v,) = struct.unpack_from("<Q", buf, i); i += 8
        elif t == 0x12:
            (v,) = struct.unpack_from("<q", buf, i); i += 8
        elif t == 0x13:
            v = None; i += 16  # decimal128 is not needed here
        else:
            raise BSONFormatError(f"unsupported BSON element type 0x{t:02x} for key '{key}'")
        if as_list:
            out.append(v)
        else:
            out[key] = v
    return out


def decode_document(raw: bytes) -> dict:
    try:  # pymongo's implementation when available
        import bson  # type: ignore

        doc = bson.decode(raw)
        return _plain(doc)
    except ImportError:
        return _decode_doc(raw, 0)


def _plain(v):
    """Convert bson objects (ObjectId, Int64, nested) to plain Python values."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if type(v).__name__ == "ObjectId":
        return str(v)
    if isinstance(v, _dt.datetime) and v.tzinfo is not None:
        return v.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    return v


_FIXED = {0x01: 8, 0x07: 12, 0x08: 1, 0x09: 8, 0x0A: 0, 0x06: 0, 0xFF: 0, 0x7F: 0,
          0x10: 4, 0x11: 8, 0x12: 8, 0x13: 16}


def doc_type(raw: bytes, key: bytes = b"type") -> str | None:
    """Read the top-level string field 'type' without decoding the whole document."""
    i, end = 4, len(raw) - 1
    while i < end:
        t = raw[i]
        j = raw.index(b"\x00", i + 1)
        name = raw[i + 1:j]
        i = j + 1
        if t == 0x02:
            (ln,) = struct.unpack_from("<i", raw, i)
            if name == key:
                return raw[i + 4:i + 4 + ln - 1].decode("utf-8", errors="replace")
            i += 4 + ln
        elif t in (0x03, 0x04):
            (ln,) = struct.unpack_from("<i", raw, i)
            i += ln
        elif t == 0x05:
            (ln,) = struct.unpack_from("<i", raw, i)
            i += 5 + ln
        elif t in _FIXED:
            i += _FIXED[t]
        else:
            return None
    return None


def window_row(doc: dict) -> dict:
    data = doc.get("data") or {}
    row = {"id": doc.get("id")}
    for k, v in data.items():
        if isinstance(v, _dt.datetime):
            v = v.isoformat()
        if isinstance(v, (dict, list)):
            continue
        row[k] = v
    return row


def export(bson_path, out_path, type_name: str = DEFAULT_TYPE, limit: int | None = None) -> int:
    """Stream the dump, write one CSV row per matching document. Returns the number of rows written."""
    needle = type_name.encode("utf-8")
    types = Counter()  # diagnostic only: types of the first 2 million documents plus all matches
    rows = []
    fields = None
    n_docs = 0
    for n_docs, raw in enumerate(iter_raw_documents(bson_path), 1):
        t = doc_type(raw) if (needle in raw or n_docs <= 2_000_000) else None
        if t is not None:
            types[t] += 1
        if n_docs % 5_000_000 == 0:
            print(f"[lifesnaps_bson] {n_docs} documents read, {len(rows)} windows kept", file=sys.stderr)
        if t != type_name:
            continue
        doc = decode_document(raw)
        row = window_row(doc)
        if fields is None:
            fields = list(row)
            missing = [f for f in ("id", "timestamp", "rmssd") if f not in fields]
            if missing:
                raise BSONFormatError(
                    f"First '{type_name}' document lacks {missing}. Keys found: {fields}. Document: {doc}. "
                    f"Fix the ASSUMPTION in pbdata/lifesnaps_bson.py and tell the advisor.")
            extra = [f for f in EXPECTED_FIELDS if f not in fields]
            if extra:
                print(f"[lifesnaps_bson] note: expected fields not present: {extra}", file=sys.stderr)
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    if not rows:
        print(f"[lifesnaps_bson] no document of type '{type_name}' in {n_docs} documents. "
              f"Types seen in the first 2 million (count):", file=sys.stderr)
        for t, c in types.most_common():
            print(f"  {c:>10}  {t}", file=sys.stderr)
        raise BSONFormatError(f"No '{type_name}' documents in {bson_path}. Pass the right name with --type.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    allf = list(dict.fromkeys(fields + [k for r in rows for k in r]))
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=allf)
        w.writeheader()
        w.writerows(rows)
    print(f"[lifesnaps_bson] wrote {len(rows)} windows of {len({r['id'] for r in rows})} users to {out_path}")
    return len(rows)


def inspect(bson_path, type_name: str = DEFAULT_TYPE, n_docs: int = 200_000, n_show: int = 3) -> None:
    types = Counter()
    shown = 0
    for k, raw in enumerate(iter_raw_documents(bson_path)):
        if k == 0:
            print("FIRST DOCUMENT:", decode_document(raw))
        t = doc_type(raw)
        types[t] += 1
        if t == type_name and shown < n_show:
            print(f"MATCH {shown + 1}:", decode_document(raw))
            shown += 1
        if k + 1 >= n_docs:
            break
    print(f"Types among the first {sum(types.values())} documents (count):")
    for t, c in types.most_common():
        print(f"  {c:>10}  {t}")
    if shown == 0:
        print(f"No '{type_name}' document among them (the dump may be ordered by type; run the export anyway).")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bson", required=True, help="path to fitbit.bson (or fitbit.bson.gz)")
    p.add_argument("--out", help="CSV to write, e.g. <lifesnaps folder>/lifesnaps_hrv_details.csv")
    p.add_argument("--type", default=DEFAULT_TYPE, help="Fitbit document type to export")
    p.add_argument("--inspect", action="store_true", help="print the first documents and types, write nothing")
    p.add_argument("--limit", type=int, default=None, help="stop after this many windows (for a quick test)")
    a = p.parse_args(argv)
    if a.inspect:
        return inspect(a.bson, a.type)
    if not a.out:
        p.error("--out is required unless --inspect is given")
    export(a.bson, a.out, a.type, a.limit)


if __name__ == "__main__":
    main()
