#!/usr/bin/env python3
"""Free model cloud tiles for Milky Way One Astro Weather.

Fetches only the cloud and rain fields for Australia from two free, open models:
  GFS  (NOAA, US government, public domain)  noaa-gfs-bdp-pds on AWS
  AIFS (ECMWF's AI model, CC BY 4.0)          ecmwf-forecasts on AWS
and writes small JSON tiles: out/<model>/<lat>/<lon>.json, one per 1 degree cell,
each holding the 0.25 degree points inside it (4 x 4), so a page reads one ~6 KB file.
Values are percent cloud (low, mid, high) and rain in tenths of mm/h, as integers.
"""
import json, os, sys, time, urllib.request, concurrent.futures as cf
import numpy as np, eccodes

LAT0, LAT1, LON0, LON1 = -45.0, -9.0, 112.0, 155.0   # Australia and Tasmania
STEPS = {"gfs": list(range(0, 121, 3)) + list(range(126, 241, 6)), "aifs": list(range(0, 241, 6))}
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
UA = {"User-Agent": "mw1-weather-tiles/1.0"}
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
ECM = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"

def get(url, rng=None, tries=4):
    for k in range(tries):
        try:
            h = dict(UA)
            if rng: h["Range"] = "bytes=%d-%s" % (rng[0], "" if rng[1] is None else rng[1])
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(2 ** k)

def exists(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=30); return True
    except Exception: return False

def decode(buf):
    """Decode one GRIB2 message to a 2D array cropped to the box; returns (lats, lons, values)."""
    g = eccodes.codes_new_from_message(buf)
    try:
        ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
        la1, lo1 = eccodes.codes_get(g, "latitudeOfFirstGridPointInDegrees"), eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees")
        dla, dlo = eccodes.codes_get(g, "jDirectionIncrementInDegrees"), eccodes.codes_get(g, "iDirectionIncrementInDegrees")
        scan = eccodes.codes_get(g, "jScansPositively")
        v = eccodes.codes_get_values(g).reshape(nj, ni)
    finally:
        eccodes.codes_release(g)
    lats = la1 + (dla if scan else -dla) * np.arange(nj)
    lons = (lo1 + dlo * np.arange(ni) + 360) % 360
    lons = np.where(lons > 180, lons - 360, lons)
    order = np.argsort(lons); lons = lons[order]; v = v[:, order]
    ia = (lats >= LAT0 - 1e-6) & (lats <= LAT1 + 1e-6); io = (lons >= LON0 - 1e-6) & (lons <= LON1 + 1e-6)
    return lats[ia], lons[io], v[np.ix_(ia, io)]

# ---------- GFS ----------
def gfs_cycle():
    now = time.time()
    for back in range(0, 48, 6):
        t = time.gmtime(now - 5 * 3600 - back * 3600)            # a run is complete ~5 h after its start
        d, c = time.strftime("%Y%m%d", t), "%02d" % (t.tm_hour // 6 * 6)
        if exists("%s/gfs.%s/%s/atmos/gfs.t%sz.pgrb2.0p25.f240.idx" % (GFS, d, c, c)): return d, c
    raise SystemExit("no complete GFS run found")

def gfs_step(d, c, s):
    base = "%s/gfs.%s/%s/atmos/gfs.t%sz.pgrb2.0p25.f%03d" % (GFS, d, c, c, s)
    lines = get(base + ".idx").decode().strip().split("\n")
    want = {"LCDC:low cloud layer": "l", "MCDC:middle cloud layer": "m", "HCDC:high cloud layer": "h", "PRATE:surface": "r"}
    out = {}
    for i, ln in enumerate(lines):
        p = ln.split(":")
        key = p[3] + ":" + p[4]
        if key in want and want[key] not in out and ("ave" not in p[5] or s == 0):
            if s != 0 and "ave" in p[5]: continue
            a = int(p[1]); b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
            la, lo, v = decode(get(base, (a, b)))
            out[want[key]] = (la, lo, v * 3600 if want[key] == "r" else v)   # kg/m2/s -> mm/h
    return out

# ---------- AIFS ----------
def aifs_cycle():
    now = time.time()
    for back in range(0, 48, 6):
        t = time.gmtime(now - 7 * 3600 - back * 3600)
        d, c = time.strftime("%Y%m%d", t), "%02d" % (t.tm_hour // 6 * 6)
        if exists("%s/%s/%sz/aifs-single/0p25/oper/%s%s0000-240h-oper-fc.index" % (ECM, d, c, d, c)): return d, c
    raise SystemExit("no complete AIFS run found")

def aifs_step(d, c, s, prev_tp):
    base = "%s/%s/%sz/aifs-single/0p25/oper/%s%s0000-%dh-oper-fc" % (ECM, d, c, d, c, s)
    out = {}
    for ln in get(base + ".index").decode().strip().split("\n"):
        j = json.loads(ln)
        k = {"lcc": "l", "mcc": "m", "hcc": "h", "tp": "tp"}.get(j["param"]) if j.get("levtype") == "sfc" else None
        if not k: continue
        la, lo, v = decode(get(base + ".grib2", (j["_offset"], j["_offset"] + j["_length"] - 1)))
        if k in "lmh" and np.nanmax(v) <= 1.0001: v = v * 100      # fraction -> percent
        out[k] = (la, lo, v)
    return out

LAND = None
def land_mask():
    """Land-sea mask from ECMWF IFS open data, so tiles over open ocean are skipped."""
    global LAND
    if LAND is not None: return LAND
    t = time.gmtime(time.time() - 8 * 3600)
    for back in range(0, 72, 6):
        tt = time.gmtime(time.time() - 8 * 3600 - back * 3600)
        d, c = time.strftime("%Y%m%d", tt), "%02d" % (tt.tm_hour // 6 * 6)
        base = "%s/%s/%sz/ifs/0p25/oper/%s%s0000-0h-oper-fc" % (ECM, d, c, d, c)
        try:
            for ln in get(base + ".index").decode().strip().split("\n"):
                j = json.loads(ln)
                if j["param"] == "lsm":
                    LAND = decode(get(base + ".grib2", (j["_offset"], j["_offset"] + j["_length"] - 1))); return LAND
        except Exception: continue
    return None

def has_land(a, b):
    m = land_mask()
    if m is None: return True
    la, lo, v = m
    ia = (la >= a - 0.5) & (la <= a + 1.5); io = (lo >= b - 0.5) & (lo <= b + 1.5)
    return bool((v[np.ix_(ia, io)] > 0.2).any())

def build(model, cyc, step_fn):
    d, c = cyc
    res = {}
    steps_all = STEPS[model]
    with cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(step_fn, d, c, s): s for s in steps_all}
        for f in cf.as_completed(futs):
            s = futs[f]
            try: res[s] = f.result()
            except Exception as e: print(model, "step", s, "failed:", e, file=sys.stderr)
    steps = sorted(s for s in res if all(k in res[s] for k in "lmh"))
    if len(steps) < len(steps_all) * 0.8: raise SystemExit("%s: only %d of %d steps" % (model, len(steps), len(steps_all)))
    la, lo, _ = res[steps[0]]["l"]
    L = {k: np.stack([res[s][k][2] for s in steps]) for k in "lmh"}
    if model == "gfs":
        R = np.stack([res[s]["r"][2] if "r" in res[s] else np.zeros_like(L["l"][0]) for s in steps])
    else:   # AIFS tp is metres accumulated from the start: rate = difference / hours
        tp = [res[s].get("tp", (0, 0, None))[2] for s in steps]
        R = np.zeros_like(L["l"])
        for i in range(1, len(steps)):
            if tp[i] is not None and tp[i - 1] is not None:
                R[i] = np.maximum(tp[i] - tp[i - 1], 0) * 1000 / (steps[i] - steps[i - 1])
        R[0] = R[1] if len(steps) > 1 else 0
    t0 = int(time.mktime(time.strptime(d + c, "%Y%m%d%H")) - time.timezone)
    times = [t0 + s * 3600 for s in steps]
    n = 0
    for a in range(int(LAT0), int(LAT1)):
        for b in range(int(LON0), int(LON1)):
            ia = np.where((la >= a - 1e-6) & (la < a + 1 - 1e-6))[0]; io = np.where((lo >= b - 1e-6) & (lo < b + 1 - 1e-6))[0]
            if not len(ia) or not len(io) or not has_land(a, b): continue
            tile = {"lat": [round(float(x), 2) for x in la[ia]], "lon": [round(float(x), 2) for x in lo[io]]}
            for k, arr in (("l", L["l"]), ("m", L["m"]), ("h", L["h"])):
                tile[k] = np.clip(np.rint(arr[:, ia][:, :, io]), 0, 100).astype(int).tolist()
            tile["r"] = np.clip(np.rint(R[:, ia][:, :, io] * 10), 0, 999).astype(int).tolist()
            p = os.path.join(OUT, model, str(a)); os.makedirs(p, exist_ok=True)
            with open(os.path.join(p, "%d.json" % b), "w") as f: json.dump(tile, f, separators=(",", ":"))
            n += 1
    meta = {"model": model, "run": "%s %sZ" % (d, c), "times": times, "tiles": n,
            "made": int(time.time()), "units": {"l,m,h": "percent", "r": "tenths of mm/h"}}
    with open(os.path.join(OUT, model, "meta.json"), "w") as f: json.dump(meta, f, separators=(",", ":"))
    print(model, meta["run"], len(steps), "steps,", n, "tiles")

if __name__ == "__main__":
    only = os.environ.get("MODELS", "gfs,aifs").split(",")
    if os.environ.get("STEPS"):
        for m in STEPS: STEPS[m] = [x for x in STEPS[m] if x in [int(y) for y in os.environ["STEPS"].split(",")]]
    ok = 0
    for m in only:
        try:
            if m == "gfs": build("gfs", gfs_cycle(), gfs_step)
            if m == "aifs": build("aifs", aifs_cycle(), lambda d, c, s: aifs_step(d, c, s, None))
            ok += 1
        except SystemExit as e: print(e, file=sys.stderr)
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump({"models": [m for m in only if os.path.exists(os.path.join(OUT, m, "meta.json"))],
                   "credit": {"gfs": "NOAA GFS (public domain)", "aifs": "ECMWF AIFS open data, CC BY 4.0"}}, f)
    sys.exit(0 if ok else 1)
