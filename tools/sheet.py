"""Printable sheets of dense codes for tacho v5 books.

  python sheet.py make book.t5 sheet.pdf "Title" [size] [spares] [colour]
                                                          size 40 = largest standard QR (2.9 KB each)
                                                          55, 70, 85, 100 = our own (5.7, 9.0, 13.0, 17.8 KB each)
  python sheet.py test test.pdf                           one page with every size, to find what a phone can read
"""
import sys, zlib

HEAD = 6

SPEC = {10: (18, 2, 68, 2, [6, 28, 50]), 15: (22, 5, 87, 1, [6, 26, 48, 70]), 20: (28, 3, 107, 5, [6, 34, 62, 90]),
        25: (26, 8, 106, 4, [6, 32, 58, 84, 110]), 30: (30, 5, 115, 10, [6, 26, 52, 78, 104, 130]),
        35: (30, 12, 121, 7, [6, 30, 54, 78, 102, 126, 150]), 40: (30, 19, 118, 6, [6, 30, 58, 86, 114, 142, 170]),
        # larger than the standard allows: our own, readable only by our app
        55: (22, 7, 126, 38, [6, 34, 62, 90, 118, 146, 174, 202, 230]),
        70: (22, 13, 126, 58, [6, 34, 62, 92, 120, 148, 176, 204, 234, 262, 290]),
        85: (22, 39, 126, 64, [6, 34, 64, 92, 120, 150, 178, 206, 236, 264, 292, 322, 350]),
        100: (22, 74, 127, 66, [6, 34, 64, 92, 122, 150, 180, 208, 236, 266, 294, 324, 352, 382, 410])}


def setup(ver):
    global VER, N, ECC, BLOCKS, AL, WORDS, CAP, GEN
    ECC, n1, d1, n2, AL = SPEC[ver]
    VER, N, BLOCKS = ver, 17 + 4 * ver, [d1] * n1 + [d1 + 1] * n2
    WORDS = sum(BLOCKS)
    CAP = WORDS - 3
    GEN = [1]
    for i in range(ECC):
        nxt = [0] * (len(GEN) + 1)
        for j, c in enumerate(GEN):
            nxt[j] ^= c
            nxt[j + 1] ^= mul(c, EXP[i])
        GEN = nxt


EXP, LOG = [0] * 512, [0] * 256
x = 1
for i in range(255):
    EXP[i], LOG[x] = x, i
    x = (x << 1) ^ (0x11D if x & 0x80 else 0)
for i in range(255, 512):
    EXP[i] = EXP[i - 255]
mul = lambda a, b: EXP[LOG[a] + LOG[b]] if a and b else 0


def rs(block):
    rem = [0] * ECC
    for b in block:
        f = b ^ rem[0]
        rem = rem[1:] + [0]
        if f:
            for j in range(ECC):
                rem[j] ^= mul(GEN[j + 1], f)
    return rem


def bch(value, poly, bits):
    v = value << bits
    while v.bit_length() > bits:
        v ^= poly << (v.bit_length() - poly.bit_length())
    return (value << bits) | v


def template():
    """Fixed patterns. Returns (grid, reserved)."""
    g = [[0] * N for _ in range(N)]
    r = [[False] * N for _ in range(N)]
    def put(y, x, v):
        if 0 <= y < N and 0 <= x < N:
            g[y][x], r[y][x] = int(v), True
    for cy, cx in ((3, 3), (3, N - 4), (N - 4, 3)):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                put(cy + dy, cx + dx, max(abs(dy), abs(dx)) not in (2, 4))
    for i in range(8, N - 8):
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    al, last = AL, AL[-1]
    for cy in al:
        for cx in al:
            if (cy, cx) in ((6, 6), (6, last), (last, 6)):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    put(cy + dy, cx + dx, max(abs(dy), abs(dx)) != 1)
    ver = bch(VER & 63, 0x1F25, 12)
    for i in range(18):
        a, b = N - 11 + i % 3, i // 3
        put(a, b, ver >> i & 1)
        put(b, a, ver >> i & 1)
    for i in range(9):                       # room for format bits
        for y, xx in ((8, i), (i, 8)):
            r[y][xx] = True
    for i in range(8):
        r[8][N - 1 - i] = r[N - 1 - i][8] = True
    return g, r


def format_cells():
    a = [(8, i) for i in range(6)] + [(8, 7), (8, 8), (7, 8)] + [(5 - i, 8) for i in range(6)]
    b = [(N - 1 - i, 8) for i in range(7)] + [(8, N - 8 + i) for i in range(8)]
    return a, b                              # most significant bit first


MASKS = [lambda y, x: (y + x) % 2 == 0, lambda y, x: y % 2 == 0, lambda y, x: x % 3 == 0,
         lambda y, x: (y + x) % 3 == 0, lambda y, x: (y // 2 + x // 3) % 2 == 0,
         lambda y, x: y * x % 2 + y * x % 3 == 0, lambda y, x: (y * x % 2 + y * x % 3) % 2 == 0,
         lambda y, x: ((y + x) % 2 + y * x % 3) % 2 == 0]


def data_cells(reserved):
    x, up = N - 1, True
    while x > 0:
        if x == 6:
            x -= 1
        for k in range(N):
            y = N - 1 - k if up else k
            for c in (x, x - 1):
                if not reserved[y][c]:
                    yield y, c
        x -= 2
        up = not up


def encode(payload):
    assert len(payload) <= CAP
    bits = "0100" + format(len(payload), "016b") + "".join(format(b, "08b") for b in payload) + "0000"
    bits = bits[:WORDS * 8]
    bits += "0" * (-len(bits) % 8)
    words = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    words += [(0xEC, 0x11)[i % 2] for i in range(WORDS - len(words))]
    blocks, p = [], 0
    for n in BLOCKS:
        blocks.append(words[p:p + n])
        p += n
    checks = [rs(b) for b in blocks]
    stream = [b[i] for i in range(BLOCKS[-1]) for b in blocks if i < len(b)] + [c[i] for i in range(ECC) for c in checks]
    bits = [w >> (7 - i) & 1 for w in stream for i in range(8)]
    base, res = template()
    cells = list(data_cells(res))
    best = None
    for m, f in enumerate(MASKS):
        g = [row[:] for row in base]
        for (y, x), b in zip(cells, bits):
            g[y][x] = b ^ f(y, x)
        fmt = bch(0b01 << 3 | m, 0x537, 10) ^ 0x5412
        for group in format_cells():
            for i, (y, x) in enumerate(group):
                g[y][x] = fmt >> (14 - i) & 1
        g[N - 8][8] = 1
        s = penalty(g)
        if best is None or s < best[0]:
            best = (s, g)
    return best[1]


def penalty(g):
    s = 0
    for grid in (g, list(zip(*g))):
        for row in grid:
            t = "".join(map(str, row))
            run = 1
            for a, b in zip(t, t[1:] + "2"):
                if a == b:
                    run += 1
                else:
                    s += run - 2 if run >= 5 else 0
                    run = 1
            s += 40 * (t.count("10111010000") + t.count("00001011101"))
    s += 3 * sum(g[y][x] == g[y][x + 1] == g[y + 1][x] == g[y + 1][x + 1] for y in range(N - 1) for x in range(N - 1))
    dark = sum(map(sum, g)) * 100 / N / N
    return s + int(abs(dark - 50) / 5) * 10


setup(40)


def decode(g):
    base, res = template()
    fmt = 0
    for y, x in format_cells()[0]:
        fmt = fmt << 1 | g[y][x]
    m = (fmt ^ 0x5412) >> 10 & 7
    if bch(0b01 << 3 | m, 0x537, 10) ^ 0x5412 != fmt:
        raise ValueError("format bits unreadable")
    f = MASKS[m]
    bits = [g[y][x] ^ f(y, x) for y, x in data_cells(res)]
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, (WORDS + ECC * len(BLOCKS)) * 8, 8)]
    blocks, checks, p = [[] for _ in BLOCKS], [[] for _ in BLOCKS], 0
    for i in range(BLOCKS[-1]):
        for k, n in enumerate(BLOCKS):
            if i < n:
                blocks[k].append(words[p]); p += 1
    for i in range(ECC):
        for k in range(len(BLOCKS)):
            checks[k].append(words[p]); p += 1
    for b, c in zip(blocks, checks):
        if rs(b) != c:
            raise ValueError("a code was misread")
    t = "".join(format(w, "08b") for b in blocks for w in b)
    n = int(t[4:20], 2)
    return bytes(int(t[20 + 8 * i:28 + 8 * i], 2) for i in range(n))


MM = 72 / 25.4
COLS, CELL, TOP, LEFT = 3, 66.0, 22.0, 6.0      # millimetres on A4


def spot(k):
    return LEFT + (k % COLS) * CELL + (CELL - 60) / 2, TOP + (k // COLS) * CELL


def shares(data, spare, layers=1):
    """Cut the file into parts and add spare parts: any missing ones, up to the number of spares, can be rebuilt."""
    room = CAP - 7
    k = -(-len(data) // room)
    m = max(spare, (-(k + spare)) % layers + spare)       # fill the last colour code with free spares
    n = -(-len(data) // k)
    assert k + m < 128
    rows = [data[i * n:(i + 1) * n].ljust(n, b"\0") for i in range(k)]
    fid = (zlib.crc32(data) & 0xFFFF).to_bytes(2, "big")
    inv = lambda v: EXP[255 - LOG[v]]
    for j in range(m):
        out = bytearray(n)
        for i in range(k):
            c = inv((255 - j) ^ i)
            table = bytes(mul(c, v) for v in range(256))
            out = bytearray(x ^ y for x, y in zip(out, rows[i].translate(table)))
        rows.append(bytes(out))
    return [b"TR" + fid + bytes([i + 1, k, m]) + r for i, r in enumerate(rows)], k, m


def make(src, pdf, title, size="40", spare="1", colour="no"):
    setup(int(size))
    from reportlab.pdfgen import canvas
    data = open(src, "rb").read()
    layers = 3 if colour.startswith("col") else 1
    parts, k, m = shares(data, int(spare), layers)
    total = len(parts) // layers
    c = canvas.Canvas(pdf, pagesize=(210 * MM, 297 * MM))
    c.setTitle(title)
    for t in range(total):
        if t % 12 == 0:
            if t:
                c.showPage()
            c.setFont("Helvetica-Bold", 13)
            c.drawString(9 * MM, 283 * MM, title)
            c.setFont("Helvetica", 8)
            c.drawString(9 * MM, 278.5 * MM, "{} codes, {:,} bytes, whole book. Any {} missing {} can be rebuilt. Open with Paper book reader.".format(total, len(data), m, "part" if m == 1 else "parts"))
        grids = [encode(p) for p in parts[t * layers:(t + 1) * layers]]
        (draw if layers == 1 else draw_colour)(c, grids[0] if layers == 1 else grids, *spot(t % 12))
        c.setFillColorRGB(0, 0, 0)
        c.drawCentredString((spot(t % 12)[0] + 30) * MM, (297 - spot(t % 12)[1] - 63) * MM, "{} / {}".format(t + 1, total))
    c.save()
    print("{} codes on {} page(s): {} parts of data + {} spare -> {}".format(total, -(-total // 12), k, m, pdf))
    return parts


def draw_colour(c, gs, left, top):
    """Layer 1 absorbs red (cyan), layer 2 green (magenta), layer 3 blue (yellow)."""
    s = 60.0 / N
    for mask in range(1, 8):
        c.setFillColorRGB(*[0 if mask >> k & 1 else 1 for k in range(3)])
        p = c.beginPath()
        for y in range(N):
            x = 0
            while x < N:
                if sum(gs[k][y][x] << k for k in range(3)) == mask:
                    e = x
                    while e < N and sum(gs[k][y][e] << k for k in range(3)) == mask:
                        e += 1
                    p.rect((left + x * s) * MM, (297 - top - (y + 1) * s) * MM, (e - x) * s * MM, s * MM)
                    x = e
                else:
                    x += 1
        c.drawPath(p, stroke=0, fill=1)


def draw(c, g, left, top):
    p = c.beginPath()
    for y, row in enumerate(g):
        x = 0
        while x < N:
            if row[x]:
                e = x
                while e < N and row[e]:
                    e += 1
                p.rect((left + x * 60.0 / N) * MM, (297 - top - (y + 1) * 60.0 / N) * MM, (e - x) * 60.0 / N * MM, 60.0 / N * MM)
                x = e
            else:
                x += 1
    c.drawPath(p, stroke=0, fill=1)


def test(pdf):
    """Each code says which size it is; the app lists the ones it could read."""
    import random
    from reportlab.pdfgen import canvas
    rnd = random.Random(1)
    c = canvas.Canvas(pdf, pagesize=(210 * MM, 297 * MM))
    c.setTitle("Print test")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(9 * MM, 283 * MM, "Print test for Paper book reader")
    c.setFont("Helvetica", 8)
    c.drawString(9 * MM, 278.5 * MM, "Print at 100% size. Photograph one code at a time, filling the width of the picture.")
    for k, v in enumerate((40, 55, 70, 85, 100)):
        setup(v)
        draw(c, encode(b"TX" + bytes([v]) + bytes(rnd.randrange(256) for _ in range(CAP - 3))), *spot(k))
        c.drawCentredString((spot(k)[0] + 30) * MM, (297 - spot(k)[1] - 63) * MM, "{}: {:.1f} KB{}".format("ABCDE"[k], CAP / 1000, ", standard QR" if v == 40 else ""))
    c.save()


if __name__ == "__main__":
    f = {"make": make, "test": test}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    f(*sys.argv[2:]) if f else print(__doc__)
