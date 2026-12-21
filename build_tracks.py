"""Convert github.com/bacinger/f1-circuits (MIT) into tracks.json:  python build_tracks.py path/to/f1-circuits"""
import glob, json, math, os, sys
COUNTRY = dict(ae="UAE", ar="Argentina", at="Austria", au="Australia", az="Azerbaijan", be="Belgium", bh="Bahrain",
    br="Brazil", ca="Canada", cn="China", de="Germany", es="Spain", fr="France", gb="Britain", hu="Hungary", it="Italy",
    jp="Japan", mc="Monaco", mx="Mexico", my="Malaysia", nl="Netherlands", pt="Portugal", qa="Qatar", ru="Russia",
    sa="Saudi Arabia", sg="Singapore", tr="Turkey", us="USA", za="South Africa")
REVERSE = {"fr-1969", "sg-2008"}        # listed against the real racing direction

def resample(pts, step):
    """Even spacing round a closed loop."""
    loop = pts + [pts[0]]
    d = [0.0]
    for p, q in zip(loop, loop[1:]): d.append(d[-1] + math.dist(p, q))
    n = round(d[-1] / step)
    out, j = [], 0
    for k in range(n):
        s = k * d[-1] / n
        while d[j+1] < s: j += 1
        t = (s - d[j]) / ((d[j+1] - d[j]) or 1)
        out.append(tuple(loop[j][a] + t * (loop[j+1][a] - loop[j][a]) for a in (0, 1)))
    return out

def spline(c):
    """Closed centripetal Catmull-Rom: no overshoot where the source points are unevenly spaced."""
    out, m = [], len(c)
    for i in range(m):
        p = [c[(i+k-1) % m] for k in range(4)]
        t = [0.0]
        for a, b in zip(p, p[1:]): t.append(t[-1] + math.sqrt(math.dist(a, b)))
        mix = lambda a, b, ta, tb, x: tuple((tb-x)/(tb-ta)*a[j] + (x-ta)/(tb-ta)*b[j] for j in (0, 1))
        for s in range(16):
            x = t[1] + (t[2]-t[1]) * s / 16
            a1, a2, a3 = (mix(p[k], p[k+1], t[k], t[k+1], x) for k in range(3))
            b1, b2 = mix(a1, a2, t[0], t[2], x), mix(a2, a3, t[1], t[3], x)
            out.append(mix(b1, b2, t[1], t[2], x))
    return out

def bend(pts, s):
    """Largest sideways offset from a straight line over the start and pit area (-12 m to 108 m)."""
    n = len(pts)
    a, b = pts[(s-3) % n], pts[(s+27) % n]
    dx, dy, L = b[0]-a[0], b[1]-a[1], math.dist(a, b)
    return max(abs((pts[(s+k) % n][0]-a[0])*dy - (pts[(s+k) % n][1]-a[1])*dx) / L for k in range(-3, 28))

def convert(path):
    ft = json.load(open(path, encoding="utf-8"))["features"][0]
    prop, c = ft["properties"], ft["geometry"]["coordinates"]
    lon0, lat0 = c[0][:2]
    k = math.cos(math.radians(lat0))
    xy = []
    for p in c:
        q = ((p[0]-lon0) * 111320 * k, (p[1]-lat0) * 110540)
        if not xy or math.dist(q, xy[-1]) > .5: xy.append(q)
    if math.dist(xy[0], xy[-1]) < 2: xy.pop()
    if prop["id"] in REVERSE: xy = xy[:1] + xy[1:][::-1]
    pts = resample(spline(xy), 4.0)
    for _ in range(3):                              # true 1:1: match the listed lap length
        k = prop["length"] / sum(math.dist(p, q) for p, q in zip(pts, pts[1:] + pts[:1]))
        pts = resample([(x*k, y*k) for x, y in pts], 4.0)
    n = len(pts)
    order = sorted(range(n), key=lambda s: min(s, n-s))             # nearest to the source start first
    start = next((s for s in order if bend(pts, s) < 1.5), min(order, key=lambda s: bend(pts, s)))
    pts = pts[start:] + pts[:start]
    ox, oy = pts[0]
    h = math.atan2(pts[25][1]-oy, pts[25][0]-ox)                    # start straight points along +x
    cs, sn = math.cos(h), math.sin(h)
    pts = [(round((x-ox)*cs + (y-oy)*sn, 2), round(-(x-ox)*sn + (y-oy)*cs, 2)) for x, y in pts]
    cc, year = prop["id"].split("-")
    print(f"{prop['id']}  length {sum(math.dist(p, q) for p, q in zip(pts, pts[1:] + pts[:1])):7.1f} (listed {prop['length']})  start moved {min(start, n-start)*4:4d} m  bend {bend(pts, 0):.1f}")
    return prop["id"], {"name": f"{COUNTRY[cc]} {year[2:]}", "circuit": prop["Name"], "pts": pts}

tracks = dict(convert(f) for f in sorted(glob.glob(os.path.join(sys.argv[1], "circuits", "*.geojson"))))
assert len({t["name"] for t in tracks.values()}) == len(tracks), "two tracks share a name"
with open("tracks.json", "w", encoding="utf-8") as f: json.dump(tracks, f, separators=(",", ":"), ensure_ascii=False)
print(len(tracks), "tracks")
