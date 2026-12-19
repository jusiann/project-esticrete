"""Düzlem geometrisi: çokgen alanı, çevresi, nokta içinde mi, nokta–doğru parçası uzaklığı, kutu birleşiminin dış sınırı."""

import math

Point = tuple[float, float]


def area(pts) -> float:
    return abs(sum(pts[i][0] * pts[i - 1][1] - pts[i - 1][0] * pts[i][1] for i in range(len(pts)))) / 2


def perimeter(pts) -> float:
    return sum(math.dist(pts[i], pts[i - 1]) for i in range(len(pts)))


def centroid(pts) -> Point:
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def inside(p, pts) -> bool:
    """Işın yöntemi; kenar üstü belirsiz."""
    x, y, result = p[0], p[1], False
    for i in range(len(pts)):
        (x1, y1), (x2, y2) = pts[i - 1], pts[i]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            result = not result
    return result


def segment_distance(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy or 1)))
    return math.dist(p, (a[0] + t * dx, a[1] + t * dy))


def outline_distance(p, pts) -> float:
    return min(segment_distance(p, pts[i - 1], pts[i]) for i in range(len(pts)))


def interior_point(pts) -> Point:
    """Çokgenin içinde kalan bir nokta (L / U biçimli mahalde ağırlık merkezi dışarıda kalabilir)."""
    m = centroid(pts)
    if inside(m, pts):
        return m
    y = m[1]
    xs = sorted(
        x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1], strict=True)
        if (y1 > y) != (y2 > y)
    )
    return ((xs[0] + xs[1]) / 2, y) if len(xs) >= 2 else pts[0]


def is_thin_rectangle(pts) -> bool:
    """4 köşeli; uzun kenar 0,25–4 m, kısa kenar 0,03–0,6 m: pencere / kapı kasası boyutunda."""
    if len(pts) != 4:
        return False
    sides = sorted(math.dist(pts[i - 1], pts[i]) for i in range(4))
    return 0.03 <= sides[0] <= 0.6 and 0.25 <= sides[3] <= 4.0


def union_outline(boxes) -> list[Point]:
    """Eksene paralel kutuların (x0, y0, x1, y1) birleşiminin dış sınırı; kutular kenardan değmeli ya da örtüşmeli."""
    xs, ys = (
        sorted({v for k in boxes for v in (k[0], k[2])}),
        sorted({v for k in boxes for v in (k[1], k[3])}),
    )

    def filled(i, j):
        return (
            0 <= i < len(xs) - 1
            and 0 <= j < len(ys) - 1
            and any(
                k[0] < (xs[i] + xs[i + 1]) / 2 < k[2] and k[1] < (ys[j] + ys[j + 1]) / 2 < k[3] for k in boxes
            )
        )

    nxt = {}
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if not filled(i, j):
                continue
            a, b, c, d = (xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])
            for (u, v), side in (
                ((a, b), (i, j - 1)),
                ((b, c), (i + 1, j)),
                ((c, d), (i, j + 1)),
                ((d, a), (i - 1, j)),
            ):
                if not filled(*side):
                    nxt[u] = v
    start = min(nxt)
    path, q = [start], nxt[start]
    while q != start:
        path.append(q)
        q = nxt[q]
    return [v for k, v in enumerate(path) if not ((path[k - 1][0] == v[0] == path[(k + 1) % len(path)][0]) or
                                                  (path[k - 1][1] == v[1] == path[(k + 1) % len(path)][1]))]  # fmt: skip
