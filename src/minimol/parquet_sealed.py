"""Read scalar FLOAT Parquet targets as uint32 bits; only selected rows become floats.

Supports flat nullable/required FLOAT, dictionary/plain V1 pages, SNAPPY/uncompressed.
No float statistics or dictionary values are interpreted as floating point here.
"""

import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Compact:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated compact header")
        b = self.data[self.pos : self.pos + n]
        self.pos += n
        return b

    def uint(self):
        result = 0
        for shift in range(0, 70, 7):
            b = self.take(1)[0]
            result |= (b & 127) << shift
            if not b & 128:
                return result
        raise ValueError("invalid varint")

    def value(self, kind, collection=False):
        if kind in {1, 2}:
            return self.take(1)[0] == 1 if collection else kind == 1
        if kind == 3:
            return int.from_bytes(self.take(1), "little", signed=True)
        if kind in {4, 5, 6}:
            u = self.uint()
            return (u >> 1) ^ -(u & 1)
        if kind == 7:
            return self.take(8)  # Deliberately raw bytes, never unpack('d').
        if kind == 8:
            return self.take(self.uint())
        if kind in {9, 10}:
            h = self.take(1)[0]
            n = h >> 4
            n = self.uint() if n == 15 else n
            if n > 100000:
                raise ValueError("oversized compact collection")
            return [self.value(h & 15, True) for _ in range(n)]
        if kind == 11:
            n = self.uint()
            if not n:
                return []
            h = self.take(1)[0]
            return [(self.value(h >> 4, True), self.value(h & 15, True)) for _ in range(n)]
        if kind == 12:
            return self.structure()
        raise ValueError("unsupported compact field")

    def structure(self):
        out = {}
        previous = 0
        while True:
            h = self.take(1)[0]
            if h == 0:
                return out
            delta, kind = h >> 4, h & 15
            if delta:
                field = previous + delta
            else:
                u = self.uint()
                field = (u >> 1) ^ -(u & 1)
            if field in out:
                raise ValueError("duplicate compact field")
            out[field] = self.value(kind)
            previous = field


def hybrid(data, width, count):
    if not 0 <= width <= 32:
        raise ValueError("invalid hybrid bit width")
    reader = Compact(data)
    out = []
    while len(out) < count:
        h = reader.uint()
        if not h:
            raise ValueError("zero hybrid run")
        if h & 1:
            groups = h >> 1
            raw = reader.take(groups * width)
            bits = int.from_bytes(raw, "little")
            mask = (1 << width) - 1
            out.extend(
                (bits >> (i * width)) & mask for i in range(min(groups * 8, count - len(out)))
            )
        else:
            n = h >> 1
            value = int.from_bytes(reader.take((width + 7) // 8), "little")
            out.extend([value] * min(n, count - len(out)))
    return np.asarray(out, np.uint32)


def float32_bits(path, column):
    f = pq.ParquetFile(path)
    idx = f.schema.names.index(column)
    schema = f.schema.column(idx)
    if (
        schema.physical_type != "FLOAT"
        or schema.max_repetition_level
        or schema.max_definition_level not in {0, 1}
    ):
        raise ValueError("flat nullable/required FLOAT column required")
    pieces = []
    validity = []
    with open(path, "rb") as stream:
        for rg in range(f.metadata.num_row_groups):
            meta = f.metadata.row_group(rg).column(idx)
            if meta.compression not in {"SNAPPY", "UNCOMPRESSED"}:
                raise ValueError("unsupported target compression")
            start = (
                meta.dictionary_page_offset if meta.has_dictionary_page else meta.data_page_offset
            )
            stream.seek(start)
            chunk = stream.read(meta.total_compressed_size)
            offset = 0
            dictionary = None
            rows = []
            valid = []
            while offset < len(chunk) and sum(len(r) for r in rows) < meta.num_values:
                header = Compact(chunk[offset:])
                h = header.structure()
                offset += header.pos
                page_type, size, compressed = h[1], h[2], h[3]
                payload = chunk[offset : offset + compressed]
                offset += compressed
                if len(payload) != compressed:
                    raise ValueError("truncated target page")
                body = (
                    bytes(pa.Codec("snappy").decompress(payload, size))
                    if meta.compression == "SNAPPY"
                    else payload
                )
                if len(body) != size:
                    raise ValueError("uncompressed target page size differs")
                if page_type == 2:
                    dh = h[7]
                    if dh[2] != 0 or len(body) != dh[1] * 4:
                        raise ValueError("plain FLOAT dictionary required")
                    dictionary = np.frombuffer(body, dtype="<u4").copy()
                    continue
                if page_type != 0:
                    raise ValueError("only V1 target data pages supported")
                dh = h[5]
                n = dh[1]
                encoding = dh[2]
                pos = 0
                if schema.max_definition_level:
                    if dh[3] != 3:
                        raise ValueError("RLE definition levels required")
                    length = struct.unpack("<I", body[:4])[0]
                    defs = hybrid(body[4 : 4 + length], 1, n)
                    pos = 4 + length
                    ok = defs == 1
                else:
                    ok = np.ones(n, bool)
                count = int(ok.sum())
                raw = body[pos:]
                if encoding in {2, 8}:
                    if dictionary is None or not raw:
                        raise ValueError("missing FLOAT dictionary/indexes")
                    indexes = hybrid(raw[1:], raw[0], count)
                    if np.any(indexes >= len(dictionary)):
                        raise ValueError("invalid dictionary index")
                    values = dictionary[indexes]
                elif encoding == 0:
                    if len(raw) != 4 * count:
                        raise ValueError("plain FLOAT page length differs")
                    values = np.frombuffer(raw, dtype="<u4")
                else:
                    raise ValueError("unsupported target encoding")
                bits = np.zeros(n, dtype="<u4")
                bits[ok] = values
                rows.append(bits)
                valid.append(ok)
            if sum(len(r) for r in rows) != meta.num_values:
                raise ValueError("target row count differs")
            pieces.extend(rows)
            validity.extend(valid)
    return np.concatenate(pieces), np.concatenate(validity)


def select_float(bits, valid, rows):
    rows = np.asarray(rows, np.int64)
    if not valid[rows].all():
        raise ValueError("selected target rows contain nulls")
    # Select integer symbols FIRST. Never view the whole source or test target as floats.
    values = bits[rows].copy().view("<f4").astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("selected target rows must all be finite")
    return values
