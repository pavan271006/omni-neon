"""Offline table import shared by the Omni desktop preview and prediction worker."""
import codecs, csv, ctypes, errno, gzip, itertools, json, math, os, re, sys, tempfile
from contextlib import closing, contextmanager
from pathlib import Path

_BAD_SENTINEL = "__OMNI_BAD_ROW__"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _bad_row(reason):
    return [_BAD_SENTINEL, reason]


def _win_copy_shared(src: Path, dst: Path) -> bool:
    """Copy a file opened with FILE_SHARE_READ|WRITE|DELETE on Windows (e.g. open in Excel)."""
    if os.name != "nt":
        return False
    from ctypes import wintypes

    GENERIC_READ = 0x80000000
    FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    INVALID_HANDLE = ctypes.c_void_p(-1).value
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.ReadFile.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    k32.ReadFile.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    h = k32.CreateFileW(str(src), GENERIC_READ, FILE_SHARE_ALL, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if h == INVALID_HANDLE or not h:
        return False
    try:
        buf = ctypes.create_string_buffer(262144)
        read = wintypes.DWORD(0)
        with dst.open("wb") as out:
            while True:
                ok = k32.ReadFile(h, buf, len(buf), ctypes.byref(read), None)
                if not ok:
                    return False
                if read.value == 0:
                    break
                out.write(buf.raw[: read.value])
        return True
    finally:
        k32.CloseHandle(h)


@contextmanager
def open_local_snapshot(p: Path, notes=None):
    """Yield a readable Path; if locked by another app like Excel, try a shared read-only snapshot."""
    try:
        with p.open("rb") as f:
            f.read(1)
        yield p
        return
    except PermissionError as exc:
        err = getattr(exc, "winerror", None) or getattr(exc, "errno", None)
        if os.name == "nt":
            with tempfile.NamedTemporaryFile(delete=False, prefix=".omni-snap-", suffix=p.suffix) as tf:
                tmp = Path(tf.name)
            try:
                if _win_copy_shared(p, tmp):
                    if notes is not None:
                        notes.append("Read snapshot of a file open in another program.")
                    yield tmp
                    return
            finally:
                tmp.unlink(missing_ok=True)
        if err in (errno.EACCES, errno.EPERM, 32, 33):
            raise PermissionError(
                f"Cannot read '{p.name}' because it is exclusively locked by another program (such as Microsoft Excel). "
                "Close the file or save a copy and try again."
            ) from exc
        raise


def detect_container(p: Path) -> str:
    """Detect actual file container by magic bytes rather than trusting extension alone."""
    with p.open("rb") as f:
        head = f.read(16)
        f.seek(0, os.SEEK_END)
        size = f.tell()
        tail = b""
        if size >= 4:
            f.seek(size - 4)
            tail = f.read(4)
    if head.startswith(b"PAR1") and tail == b"PAR1":
        return "parquet"
    if head.startswith(b"\x1f\x8b"):
        return "gzip_csv"
    if head.startswith(b"PK\x03\x04"):
        return "xlsx"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "xls"
    return "csv"


def workbook(p: Path, sheet=None, list_only=False, skip_bad=False, kind=None):
    kind = kind or detect_container(p)
    old = (kind == "xls") or (kind not in ("xlsx",) and p.suffix.lower() == ".xls")
    fh = None
    cache = None
    cache_fh = None
    if old:
        import xlrd
        book = xlrd.open_workbook(str(p), on_demand=True)
    else:
        import openpyxl
        fh = p.open("rb")
        book = openpyxl.load_workbook(fh, read_only=True, data_only=False, keep_links=False)
    try:
        names = book.sheet_names() if old else [ws.title for ws in book.worksheets]
        check(names, "No worksheets found.")
        if list_only:
            yield names
            return
        if sheet is None:
            check(len(names) == 1, "Choose one worksheet in Omni.")
            sheet = names[0]
        check(sheet in names, "The selected worksheet has changed. Reopen the workbook.")
        if old:
            tab = book.sheet_by_name(sheet)
            for i in range(tab.nrows):
                row = []
                bad_reason = None
                for j, cell in enumerate(tab.row(i)):
                    if cell.ctype == xlrd.XL_CELL_ERROR:
                        msg = f"Excel error in row {i + 1}, column {j + 1}"
                        if not skip_bad:
                            raise ValueError(msg + ".")
                        bad_reason = msg
                        break
                    x = cell.value
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            x = xlrd.xldate_as_datetime(x, book.datemode)
                        except Exception:
                            if not skip_bad:
                                raise ValueError(f"Invalid Excel date in row {i + 1}, column {j + 1}.")
                            bad_reason = f"invalid Excel date in row {i + 1}, column {j + 1}"
                            break
                    elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                        x = bool(x)
                    elif isinstance(x, float) and x.is_integer():
                        x = int(x)
                    row.append(str(x))
                yield (i + 1, _bad_row(bad_reason)) if bad_reason else (i + 1, row)
        else:
            tab = book[sheet]
            tab.reset_dimensions()
            saved = None
            for i, cells in enumerate(tab.rows, 1):
                row = []
                bad_reason = None
                for j, cell in enumerate(cells):
                    x = cell.value
                    if cell.data_type == "f":
                        if saved is None:
                            cache_fh = p.open("rb")
                            cache = openpyxl.load_workbook(cache_fh, read_only=True, data_only=True, keep_links=False)
                            cache[sheet].reset_dimensions()
                            saved = iter(cache[sheet].rows)
                            pos = 0
                        while pos < i:
                            cached = next(saved, ())
                            pos += 1
                        if j >= len(cached) or (cached[j].value is None and cached[j].data_type != "s"):
                            msg = f"Formula in {cell.coordinate} has no saved result"
                            if not skip_bad:
                                raise ValueError(msg + ". Recalculate and save in Excel, or paste values.")
                            bad_reason = msg
                            break
                        cell = cached[j]
                        x = cell.value
                    if cell.data_type == "e":
                        msg = f"Excel error in row {i}, column {j + 1}"
                        if not skip_bad:
                            raise ValueError(msg + ". Fix the cell first.")
                        bad_reason = msg
                        break
                    if isinstance(x, float) and x.is_integer():
                        x = int(x)
                    row.append("" if x is None else str(x))
                yield (i, _bad_row(bad_reason)) if bad_reason else (i, row)
    finally:
        if old:
            book.release_resources()
        else:
            if cache is not None:
                cache.close()
            if cache_fh is not None:
                cache_fh.close()
            book.close()
            if fh is not None:
                fh.close()


def _detect_encoding(p: Path, opener, skip_bad=False):
    with opener(p, "rb") as stream:
        head = stream.read(65536)
        if head.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            return "utf-32"
        if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return "utf-16"
        dec = codecs.getincrementaldecoder("utf-8-sig")()
        try:
            chunk = head
            while chunk:
                if b"\0" in chunk:
                    if not skip_bad or chunk.count(b"\0") > max(8, len(chunk) // 20):
                        raise ValueError("Binary or unmarked Unicode file. Export as UTF-8 CSV.")
                dec.decode(chunk, False)
                chunk = stream.read(262144)
            dec.decode(b"", True)
            return "utf-8-sig"
        except UnicodeDecodeError:
            pass
    with opener(p, "rb") as stream:
        dec = codecs.getincrementaldecoder("cp1252")()
        try:
            while True:
                chunk = stream.read(262144)
                if not chunk:
                    break
                if b"\0" in chunk:
                    if not skip_bad or chunk.count(b"\0") > max(8, len(chunk) // 20):
                        raise ValueError("Binary or unmarked Unicode file. Export as UTF-8 CSV.")
                dec.decode(chunk, False)
            dec.decode(b"", True)
            return "cp1252"
        except UnicodeDecodeError:
            pass
    return "latin-1"


def numeric(s):
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def _is_float_token(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _detect_csv_layout(sample_lines, headerless):
    first = sample_lines[0]
    stripped = first.rstrip("\r\n").lstrip(" ")
    if stripped.lower().startswith("sep=") and len(stripped) == 5 and stripped[4] in ",;|\t":
        return stripped[4], False, 1
    skip_comments = 0
    if not headerless:
        while skip_comments < len(sample_lines) - 1 and sample_lines[skip_comments].lstrip().startswith("#"):
            skip_comments += 1
    lines = sample_lines[skip_comments:] if skip_comments else sample_lines

    def parse_widths(sep, skip_sp):
        rows = [
            r
            for r in csv.reader(lines, delimiter=sep, strict=True, skipinitialspace=skip_sp)
            if r and not (len(r) == 1 and r[0] and not r[0].strip())
        ]
        if not rows:
            return []
        w_hdr = len(rows[0])
        out = []
        for r in rows:
            while len(r) > w_hdr and r[-1] == "":
                r = r[:-1]
            out.append(len(r))
        return out

    def rank(sep, skip_sp=False):
        try:
            widths = parse_widths(sep, skip_sp)
        except csv.Error:
            try:
                widths = [len(r) for r in csv.reader(lines, delimiter=sep, skipinitialspace=skip_sp) if r]
            except csv.Error:
                return (-1, 0, 0)
        if not widths or widths[0] < 2:
            return (0, 0, 0)
        return (sum(w == widths[0] for w in widths) + 1, widths[0], -sum(abs(w - widths[0]) for w in widths))

    sep = max(",;\t|", key=lambda s: rank(s, False))
    best = rank(sep, False)
    skip_sp = False
    if best[0] > 0:
        try:
            w0 = parse_widths(sep, False)
        except csv.Error:
            w0 = []
        if not w0 or any(w != w0[0] for w in w0):
            try:
                w1 = parse_widths(sep, True)
            except csv.Error:
                w1 = []
            if w1 and w1[0] >= 2 and all(w == w1[0] for w in w1):
                skip_sp = True
    else:
        hdr = lines[0].strip()
        toks = hdr.split()
        if (
            len(toks) >= 2
            and re.fullmatch(r"[\w.-]+( +[\w.-]+)+", hdr)
            and len(lines) > 1
            and all(len(s.split()) == len(toks) for s in lines[1:16] if s.strip())
            and any(any(numeric(tok) for tok in s.split()) for s in lines[1:16] if s.strip())
        ):
            sep = " "
            skip_sp = True
    return sep, skip_sp, skip_comments


def _scan_csv_blocks(p: Path, opener, encoding: str, headerless: bool):
    """Find contiguous multi-column table blocks (skipping title/metadata lines or identifying multi-table CSVs)."""
    if headerless:
        return [], None, False, 0
    lines_raw = []
    quotes = 0
    with opener(p, "rt", encoding=encoding, newline="") as f:
        for i, line in enumerate(f, 1):
            lines_raw.append((i, line))
            quotes += line.count('"')
            if (i >= 400 and quotes % 2 == 0) or i >= 500:
                break
    nonempty = [(i, l) for i, l in lines_raw if l.strip()]
    if len(nonempty) < 3:
        return [], None, False, 0
    # If line 1 starts with sep=, leave standard flow.
    first_sep = nonempty[0][1].rstrip("\r\n").lstrip(" ")
    if first_sep.lower().startswith("sep=") and len(first_sep) == 5 and first_sep[4] in ",;|\t":
        return [], None, False, 0
    # Skip leading # comments for block scanning.
    idx0 = 0
    while idx0 < len(nonempty) - 1 and nonempty[idx0][1].lstrip().startswith("#"):
        idx0 += 1
    body = nonempty[idx0:]
    if len(body) < 3:
        return [], None, False, 0

    best_cfg = None
    for sep in (",", ";", "\t", "|"):
        for skip_sp in (False, True):
            parsed = []
            reader = csv.reader((txt for _, txt in body), delimiter=sep, skipinitialspace=skip_sp)
            prev_end = 0
            try:
                for row in reader:
                    start_ln = body[prev_end][0] if prev_end < len(body) else body[-1][0]
                    end_ln = body[min(reader.line_num - 1, len(body) - 1)][0]
                    prev_end = reader.line_num
                    if not row or (len(row) == 1 and row[0] and not row[0].strip()):
                        continue
                    parsed.append((start_ln, end_ln, row))
            except csv.Error:
                continue
            blocks = []
            cur = None
            gap_lines = []
            for start_ln, end_ln, row in parsed:
                w = len(row)
                if cur is not None:
                    while w > cur["cols"] and row[w - 1] == "":
                        w -= 1
                if w >= 2 and cur is not None and w == cur["cols"]:
                    cur["end_line"] = end_ln
                    cur["count"] += 1
                    gap_lines = []
                else:
                    if cur is not None and cur["count"] >= 2:
                        blocks.append((cur, gap_lines))
                        gap_lines = []
                    elif cur is not None:
                        gap_lines.append((start_ln, row))
                    if w >= 2:
                        cur = dict(start_line=start_ln, end_line=end_ln, cols=w, count=1, header=[c.strip() for c in row[:w]])
                    else:
                        cur = None
                        gap_lines.append((start_ln, row))
            if cur is not None and cur["count"] >= 2:
                blocks.append((cur, gap_lines))
            if not blocks:
                continue
            # Merge adjacent same-width blocks separated by malformed rows, and reject tiny/non-header
            # runs (e.g. consecutive malformed rows at EOF or mid-table) from masquerading as a second table.
            def _plausible_table_header(hdr):
                cleaned = [c.strip() for c in hdr]
                if len(cleaned) < 2 or any(not c or len(c) > 80 for c in cleaned):
                    return False
                if any(numeric(c) for c in cleaned):
                    return False
                if any(c.lower() in {"na", "n/a", "nan", "null", "none", "-", "--", "unknown"} for c in cleaned):
                    return False
                return len({c.lower() for c in cleaned}) == len(cleaned)

            merged = [blocks[0][0]]
            pending_gap = []
            for blk, gap in blocks[1:]:
                prev = merged[-1]
                all_gap = pending_gap + gap
                has_title_sep = any(len(r) == 1 and r[0].strip() and not numeric(r[0].strip()) for _, r in all_gap)
                hdr_ok = _plausible_table_header(blk["header"])
                if blk["cols"] == prev["cols"] and not (has_title_sep and hdr_ok):
                    # Check if gap looks like malformed rows inside the same table rather than a section break
                    if not all_gap or any(len(r) > 1 or numeric(r[0].strip()) for _, r in all_gap) or not hdr_ok:
                        prev["end_line"] = blk["end_line"]
                        prev["count"] += blk["count"]
                        pending_gap = []
                        continue
                has_gap = blk["start_line"] > prev["end_line"] + 1
                has_spaced_title = has_title_sep and blk["start_line"] > prev["end_line"] + 2
                min_rows = 2 if has_spaced_title else (3 if has_gap else 5)
                if not hdr_ok or blk["count"] < min_rows:
                    pending_gap = all_gap + [(blk["start_line"], blk["header"])]
                    continue
                pending_gap = []
                merged.append(blk)
            blocks = merged
            score = (sum(b["count"] for b in blocks), max(b["cols"] for b in blocks), -int(skip_sp))
            if best_cfg is None or score > best_cfg[0]:
                best_cfg = (score, sep, skip_sp, blocks)
    if best_cfg is None:
        return [], None, False, 0
    _, sep, skip_sp, blocks = best_cfg
    # Only engage block selection when there's a leading preamble before block 0 OR multiple distinct blocks.
    first_noncomment_line = body[0][0]
    has_preamble = blocks[0]["start_line"] > first_noncomment_line
    if len(blocks) == 1 and not has_preamble:
        return [], None, False, 0
    # Guard against a single malformed file where only 2 tiny lines accidentally share a comma.
    if len(blocks) == 1 and has_preamble and blocks[0]["count"] < 2:
        return [], None, False, 0
    # Verify that lines before blocks[0] really are 1-column title/metadata lines (no delimiter).
    if len(blocks) == 1 and has_preamble:
        preamble_lines = [l for ln, l in body if ln < blocks[0]["start_line"]]
        if any(sep in l for l in preamble_lines):
            # Preamble contains delimiter (e.g. a broken row), let standard strict/skip_bad handle it!
            return [], None, False, 0
    return blocks, sep, skip_sp, len(lines_raw)


def _iter_csv_records(p: Path, opener, encoding: str, sep: str, skip_sp: bool, start_line: int, end_line: int | None, skip_bad: bool):
    with opener(p, "rt", encoding=encoding, newline="") as f:
        skipped_phys = 0
        first_data = None
        for ln, line in enumerate(f, 1):
            if ln < start_line or not line.strip():
                skipped_phys += 1
                continue
            first_data = line
            break
        if first_data is None:
            return
        if end_line is not None:
            def bounded():
                yield first_data
                cur = skipped_phys + 1
                for line in f:
                    cur += 1
                    if cur > end_line:
                        break
                    yield line
            stream = bounded()
        else:
            stream = itertools.chain([first_data], f)
        while True:
            rows = csv.reader(stream, delimiter=sep, strict=True, skipinitialspace=skip_sp)
            prev_end = 0
            try:
                for row in rows:
                    row_start = skipped_phys + prev_end + 1
                    prev_end = rows.line_num
                    if not row or (len(row) == 1 and row[0] and not row[0].strip()):
                        continue
                    if any("\0" in s for s in row):
                        if not skip_bad:
                            raise ValueError(f"Unexpected null character near line {row_start}.")
                        yield row_start, _bad_row("unexpected null byte")
                        continue
                    yield row_start, row
                break
            except csv.Error as e:
                err_line = skipped_phys + rows.line_num
                start_err = skipped_phys + prev_end + 1
                span = rows.line_num - prev_end
                if not skip_bad or span <= 0 or span > 1:
                    msg = f"Check quotes near line {start_err}" if span <= 1 else f"Unclosed quote starting at line {start_err} (spans {span} lines)"
                    raise ValueError(f"{msg}: {e}") from e
                yield err_line, _bad_row(f"malformed quotes ({e})")
                skipped_phys = err_line


def source(p: Path, notes: list, sheet, headerless=False, skip_bad=False, table_index=None, list_tables=False):
    kind = detect_container(p)
    if kind in ("xlsx", "xls"):
        notes.append("Excel uses saved values. Macros are never run.")
        yield from workbook(p, sheet, list_only=list_tables, skip_bad=skip_bad, kind=kind)
        return
    opener = gzip.open if kind == "gzip_csv" else open
    encoding = _detect_encoding(p, opener, skip_bad=skip_bad)
    if encoding != "utf-8-sig":
        notes.append("Encoding: " + encoding)
    csv.field_size_limit(16777216)

    blocks, blk_sep, blk_skip_sp, scanned_lines = _scan_csv_blocks(p, opener, encoding, headerless)
    if list_tables:
        yield [dict(index=idx + 1, start_line=b["start_line"], end_line=b["end_line"], cols=b["cols"], rows=b["count"] - 1, header=b["header"][:6]) for idx, b in enumerate(blocks)]
        return
    if blocks:
        if len(blocks) > 1 and table_index is None:
            desc = "; ".join(f"Table {i + 1} (line {b['start_line']}, {b['cols']} cols: {', '.join(b['header'][:3])})" for i, b in enumerate(blocks[:5]))
            raise ValueError(f"Multiple tables detected in CSV: {desc}. Choose one table.")
        chosen_idx = (table_index - 1) if table_index is not None else 0
        check(0 <= chosen_idx < len(blocks), f"Table {table_index} does not exist (found {len(blocks)} table(s)).")
        blk = blocks[chosen_idx]
        if blk["start_line"] > 1:
            notes.append(f"Skipped {blk['start_line'] - 1} title/metadata line(s) before table header (line {blk['start_line']}).")
        if blk_sep != ",":
            notes.append("Separator: " + {";": "semicolon", "\t": "tab", "|": "pipe", " ": "space"}[blk_sep])
        if blk_skip_sp:
            notes.append("Trimmed spaces after delimiters.")
        end_ln = blk["end_line"] if (len(blocks) > 1 and (chosen_idx < len(blocks) - 1 or scanned_lines < 400)) else None
        yield from _iter_csv_records(p, opener, encoding, blk_sep, blk_skip_sp, blk["start_line"], end_ln, skip_bad)
        return

    with opener(p, "rt", encoding=encoding, newline="") as f:
        sample = []
        quotes = 0
        for line in f:
            if line.strip() or quotes % 2:
                sample.append(line)
                quotes += line.count('"')
                if len(sample) >= 32 and sum(len(s) for s in sample) >= 4096 and quotes % 2 == 0:
                    break
        check(sample, "No rows found.")
    sep, skip_sp, offset = _detect_csv_layout(sample, headerless)
    if sep != ",":
        notes.append("Separator: " + {";": "semicolon", "\t": "tab", "|": "pipe", " ": "space"}[sep])
    if skip_sp and sep != " ":
        notes.append("Trimmed spaces after delimiters.")
    if offset and not sample[0].rstrip("\r\n").lstrip(" ").lower().startswith("sep="):
        notes.append(f"Skipped {offset} leading comment line(s).")
    with opener(p, "rt", encoding=encoding, newline="") as f:
        consumed = 0
        start_ln = None
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            if consumed < offset:
                consumed += 1
                continue
            start_ln = ln
            break
    if start_ln is None:
        return
    yield from _iter_csv_records(p, opener, encoding, sep, skip_sp, start_ln, None, skip_bad)


def _infer_headerless_mixed(titles, preview_rows) -> bool:
    if all(numeric(s) for s in titles if s.strip()) and any(s.strip() for s in titles):
        return True
    if not preview_rows or len(titles) < 2:
        return False
    def kind_of(v):
        s = v.strip()
        if not s:
            return "empty"
        return "num" if numeric(s) else "str"
    t_kinds = [kind_of(x) for x in titles]
    if "num" not in t_kinds:
        return False
    match_cols = 0
    for j, tk in enumerate(t_kinds):
        col_vals = [r[j].strip() for r in preview_rows if j < len(r) and r[j].strip()]
        if not col_vals:
            continue
        if tk == "num" and all(numeric(v) for v in col_vals) or tk == "str" and titles[j].strip() in col_vals:
            match_cols += 1
    return match_cols == sum(1 for tk in t_kinds if tk != "empty") and match_cols >= 2


def parse(p: Path, headerless=False, sheet=None, peek=False, skip_bad=False, max_bad_frac=0.05, table_index=None, sample_rows=5, sample_cols=8, collect_rows=False):
    check(0.0 <= max_bad_frac <= 1.0, "Corruption threshold must be between 0.0 and 1.0.")
    effective_skip = bool(skip_bad and max_bad_frac > 0.0)
    notes = []
    with open_local_snapshot(p, notes) as snap:
        kind = detect_container(snap)
        excel = kind in ("xlsx", "xls")
        row_noun = "Excel row" if excel else "line"
        with closing(source(snap, notes, sheet, headerless, skip_bad=effective_skip, table_index=table_index)) as rows:
            def nonempty():
                for line_no, r in rows:
                    if r and r[0] == _BAD_SENTINEL:
                        yield line_no, r
                        continue
                    if excel:
                        while r and r[-1] == "":
                            r.pop()
                        if not r:
                            continue
                    yield line_no, r

            it = nonempty()
            hdr_item = next(it, None)
            check(hdr_item, "No data found.")
            hdr_line, titles = hdr_item
            check(not (titles and titles[0] == _BAD_SENTINEL), f"Malformed header at {row_noun} {hdr_line}: {titles[1] if len(titles) > 1 else 'invalid header'}.")
            first_item = next(it, None)
            first = first_item[1] if first_item is not None else None
            if excel and first is not None and len(titles) < len(first):
                titles = titles + [""] * (len(first) - len(titles))
            count = None
            labels = []
            ask = False
            if headerless:
                names = ["column_" + str(i + 1) for i in range(len(titles))]
                notes.append("First row retained as data.")
            elif (
                len(titles) >= 4
                and first
                and first[0] != _BAD_SENTINEL
                and titles[0].isdecimal()
                and titles[1].isdecimal()
                and int(titles[1]) == len(first) - 1
                and len(first) > 1
                and first[-1].isdecimal()
                and all(s.strip() and not s.isdecimal() for s in titles[2:])
                and len(set(titles[2:])) == len(titles) - 2
            ):
                count = int(titles[0])
                labels = titles[2:]
                names = [f"feature_{i + 1}" for i in range(len(first) - 1)] + ["target"]
                notes.append("Class labels   " + "   ·   ".join(f"{i} = {s}" for i, s in enumerate(labels[:6])))
            else:
                names = []
                used = set()
                reserved = {re.sub(r"[\r\n\t]+", " ", s).strip() for s in titles}
                for j, raw in enumerate(titles):
                    clean = re.sub(r"[\r\n\t]+", " ", raw).strip()
                    base = clean or f"column_{j + 1}"
                    if base.startswith(("__hist_", "__extra_")):
                        base = "input" + base
                    name = base
                    k = 1
                    while name in used or (name != clean and name in reserved):
                        k += 1
                        name = f"{base}_{k}"
                    check(not any(ord(c) < 32 for c in name), "Remove control characters from column names.")
                    names.append(name)
                    used.add(name)
                if names != titles:
                    notes.append("Cleaned blank, repeated or padded headings. Review the preview.")

            raw_hdr_norm = [re.sub(r"[\r\n\t]+", " ", s).strip() for s in titles]
            sample = []
            hdr_probe_rows = []
            all_rows = [] if collect_rows else None
            n = 0
            extra = 0
            pads = 0
            rep_hdrs = 0
            bad_rows = []
            row_idx = 0
            chain_items = ([hdr_item] if headerless else []) + ([first_item] if first_item is not None else [])
            for line_no, row in itertools.chain(chain_items, it):
                row_idx += 1
                if row and row[0] == _BAD_SENTINEL:
                    reason = row[1]
                    check(effective_skip, f"{row_noun.capitalize()} {line_no} (data row {row_idx}): {reason}.")
                    bad_rows.append(dict(line=line_no, data_row=row_idx, reason=reason))
                    continue
                if len(row) > len(names) and all(s == "" for s in row[len(names) :]):
                    extra += 1
                    row = row[: len(names)]
                if len(row) < len(names) and (excel or (not labels and all(not k.strip() for k in titles[len(row) :]))):
                    row = list(row) + [""] * (len(names) - len(row))
                    pads += 1
                if not headerless and not labels and len(row) == len(names) and [re.sub(r"[\r\n\t]+", " ", c).strip() for c in row] == raw_hdr_norm:
                    check(effective_skip, f"Repeated header found at {row_noun} {line_no} (data row {row_idx}).")
                    rep_hdrs += 1
                    continue
                reason = None
                if len(row) < len(names):
                    reason = f"too few fields (got {len(row)}, expected {len(names)})"
                elif len(row) > len(names):
                    reason = f"extra non-empty fields (got {len(row)}, expected {len(names)})"
                elif labels and not (row[-1].isdecimal() and int(row[-1]) < len(labels)):
                    reason = f"invalid class index {row[-1]!r}"
                if reason:
                    if not effective_skip:
                        check(len(row) == len(names), f"Data row {row_idx} ({row_noun} {line_no}) has {len(row)} fields. Expected {len(names)}. Check separators or missing cells.")
                        check(False, f"Invalid class index in data row {row_idx} ({row_noun} {line_no}).")
                    bad_rows.append(dict(line=line_no, data_row=row_idx, reason=reason))
                    continue
                if len(hdr_probe_rows) < 5:
                    hdr_probe_rows.append(list(row))
                if all_rows is not None:
                    all_rows.append(list(row))
                elif sample_rows <= 0 or len(sample) < sample_rows:
                    row_slice = row if sample_cols <= 0 else row[:sample_cols]
                    sample.append([s[:200] for s in row_slice])
                n += 1
                if peek and not collect_rows and count is None and n >= max(5, sample_rows):
                    break
            if not headerless and not labels:
                ask = _infer_headerless_mixed(titles, hdr_probe_rows)
            total = n + len(bad_rows)
            check(n, f"No usable data rows found. Skipped {len(bad_rows)} malformed row(s)." if bad_rows else "No data rows found.")
            if bad_rows:
                bad_frac = len(bad_rows) / total
                details_preview = "; ".join(f"{row_noun} {d['line']} ({d['reason']})" for d in bad_rows[:5])
                if len(bad_rows) > 5:
                    details_preview += f"; ... and {len(bad_rows) - 5} more"
                check(
                    n >= 2 and bad_frac <= max_bad_frac,
                    f"Malformed rows exceed corruption threshold ({len(bad_rows)}/{total} = {bad_frac:.1%} > {max_bad_frac:.1%}). {details_preview}.",
                )
                skip_msg = f"Skipped {len(bad_rows)} malformed row(s) of {total} ({bad_frac:.1%}, limit {max_bad_frac:.0%}): {details_preview}. Potential data loss: review skipped rows."
                notes.append(skip_msg)
            else:
                skip_msg = ""
            if rep_hdrs:
                notes.append(f"Skipped {rep_hdrs} repeated header row(s).")
            check(count is None or count == total, f"The header declares {count} rows but there are {total}.")
            if extra:
                notes.append(f"Ignored empty trailing fields on {extra} rows.")
            if pads and not excel:
                notes.append(f"Filled unnamed trailing cells on {pads} rows.")
            out = dict(
                fields=names,
                sample=sample,
                notice="  ".join(notes),
                rows=n,
                ask=ask,
                skipped_rows=len(bad_rows),
                skipped_details=bad_rows,
                skipped_notice=skip_msg,
            )
            if collect_rows:
                out["data"] = all_rows
                out["labels"] = labels
            return out


_NA_NUM_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "<na>"})
_NA_STR_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "<na>"})


def read_frame(
    pd_mod,
    path: Path,
    columns=None,
    notes=None,
    headerless: bool = False,
    sheet=None,
    skip_bad: bool = False,
    max_bad_frac: float = 0.05,
    report=None,
    table_index=None,
    *,
    str_cols=None,
):
    """Load any supported table (CSV/TSV/GZ/Excel/Parquet) into a pandas DataFrame.

    Preserves exact 10-argument positional signature expected by Omni.exe manual-row editor
    and shared by run_omni.py CLI execution.
    """
    p = Path(path)
    snap_notes = []
    with open_local_snapshot(p, snap_notes) as snap:
        kind = detect_container(snap)
        if kind == "parquet":
            df = pd_mod.read_parquet(snap)
            if notes is not None:
                notes.extend(snap_notes)
            if report is not None and isinstance(report, dict):
                report.update(rows=len(df), skipped_rows=0, skipped_details=[], skipped_notice="", notice="  ".join(snap_notes))
            return df.reindex(columns=list(columns)) if columns is not None else df

        res = parse(
            snap,
            headerless=headerless,
            sheet=sheet,
            peek=False,
            skip_bad=skip_bad,
            max_bad_frac=max_bad_frac,
            table_index=table_index,
            sample_rows=0,
            sample_cols=0,
            collect_rows=True,
        )
    if notes is not None:
        notes.extend(snap_notes)
        if res.get("notice"):
            notes.append(res["notice"])
    if report is not None and isinstance(report, dict):
        report.update({k: res[k] for k in ("rows", "skipped_rows", "skipped_details", "skipped_notice", "notice")})

    names = res["fields"]
    raw_rows = res.get("data") or []
    labels = res.get("labels") or []
    if not raw_rows:
        df = pd_mod.DataFrame(columns=names)
        return df.reindex(columns=list(columns)) if columns is not None else df

    str_col_set = set(str_cols) if str_cols else set()
    col_data = {}
    n_cols = len(names)
    for j, name in enumerate(names):
        col_vals = [r[j] for r in raw_rows]
        if labels and j == n_cols - 1:
            col_data[name] = [labels[int(v)] if v.isdecimal() and int(v) < len(labels) else v for v in col_vals]
            continue
        cleaned_num = [None if (v == "" or v.strip().lower() in _NA_NUM_TOKENS) else v for v in col_vals]
        non_null = [v.strip() for v in cleaned_num if v is not None]
        has_leading_zero_code = any(
            len(v) >= 2 and v[0] == "0" and v.isdigit() for v in non_null
        )
        if (
            name not in str_col_set
            and not has_leading_zero_code
            and non_null
            and any(numeric(v) for v in non_null)
            and all(_is_float_token(v) for v in non_null)
        ):
            col_data[name] = pd_mod.to_numeric(pd_mod.Series(cleaned_num, dtype="object"), errors="coerce")
        else:
            col_data[name] = pd_mod.Series(
                [None if (v == "" or v.strip().lower() in _NA_STR_TOKENS) else v for v in col_vals],
                dtype="object",
            )

    df = pd_mod.DataFrame(col_data)
    return df.reindex(columns=list(columns)) if columns is not None else df


def preview(path: Path, headerless=False, peek=False, sheet=None, skip_bad=False, max_bad_frac=0.05, table_index=None, sample_rows=5, sample_cols=8):
    notes = []
    with open_local_snapshot(path, notes) as snap:
        kind = detect_container(snap)
        if kind != "parquet":
            res = parse(snap, headerless, sheet, peek, skip_bad=skip_bad, max_bad_frac=max_bad_frac, table_index=table_index, sample_rows=sample_rows, sample_cols=sample_cols)
            if notes:
                res["notice"] = ("  ".join(notes) + "  " + res["notice"]).strip()
            return res
        import pyarrow.parquet as pq
        f = pq.ParquetFile(snap)
        try:
            names = f.schema_arrow.names
            check(f.metadata.num_rows and names and len(names) == len(set(names)) and all(s.strip() for s in names), "Check the Parquet columns.")
            cols = names if sample_cols <= 0 else names[:sample_cols]
            bsz = f.metadata.num_rows if sample_rows <= 0 else min(sample_rows, f.metadata.num_rows)
            batch = next(f.iter_batches(max(1, bsz), columns=cols))
            num_rows = f.metadata.num_rows
            sample_out = [[("" if row.get(s) is None else str(row.get(s)))[:200] for s in cols] for row in batch.to_pylist()]
        finally:
            if hasattr(f, "close"):
                f.close()
            del f
        return dict(
            fields=names,
            sample=sample_out,
            rows=num_rows,
            notice="  ".join(notes),
            skipped_rows=0,
            skipped_details=[],
            skipped_notice="",
        )


def list_sources(path: Path):
    """List worksheets (Excel) or tables (multi-table CSV) if ambiguous."""
    notes = []
    with open_local_snapshot(path, notes) as snap:
        kind = detect_container(snap)
        if kind in ("xlsx", "xls"):
            with closing(workbook(snap, list_only=True, kind=kind)) as book:
                return {"kind": "sheets", "items": next(book)}
        if kind == "parquet":
            return {"kind": "none", "items": []}
        with closing(source(snap, notes, None, list_tables=True)) as res:
            blocks = next(res, [])
            if len(blocks) > 1:
                return {"kind": "tables", "items": blocks}
            return {"kind": "none", "items": []}


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        path = Path(sys.argv[1])
        opts = sys.argv[2:]
        if "sheets" in opts:
            info = list_sources(path)
            print(json.dumps(info["items"] if info["kind"] == "sheets" else []))
        elif "sources" in opts:
            print(json.dumps(list_sources(path)))
        else:
            max_bad = float(next((v[7:] for v in opts if v.startswith("maxbad=")), 0.05))
            tbl_arg = next((v[6:] for v in opts if v.startswith("table=")), None)
            tbl_idx = int(tbl_arg) if tbl_arg else None
            srows = int(next((v[6:] for v in opts if v.startswith("srows=")), 5))
            scols = int(next((v[6:] for v in opts if v.startswith("scols=")), 8))
            result = preview(
                path,
                "noheader" in opts,
                "sample" in opts,
                next((v[6:] for v in opts if v.startswith("sheet=")), None),
                "skipbad" in opts,
                max_bad,
                tbl_idx,
                srows,
                scols,
            )
            print(json.dumps(result))
    except UnicodeError:
        print("Check the encoding. Export as UTF-8 CSV.")
        sys.exit(1)
    except Exception as exc:
        print(str(exc))
        sys.exit(1)
