#!/usr/bin/env python3
"""Fetch RASP UK point forecasts for Portmoak and assess wave likelihood.

Uses the public app19.php endpoint referenced by the RASP desktop viewer.
No external dependencies required (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import html
import math
import os
import re
import sys
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

# Exact coordinates from RASP's airfield_sites.js ("Scottish Gliding Centre")
PORTMOAK_LAT = 56.1890376
PORTMOAK_LON = -3.3218315

APP19_URL = "https://app.stratus.org.uk/blip/help/app19.php"

PRESS_LEVELS = ["press950", "press850", "press700", "press500"]
WIND_LEVEL_PARAMS = [
    f"{p}{suffix}" for p in PRESS_LEVELS for suffix in ("", "wspd", "wdir")
]
SURFACE_PARAMS = [
    "sfcwindspd",
    "sfcwinddir",
    "blwindspd",
    "blwinddir",
    "blwindshear",
    "blcloudpct",
    "zsfclcl",
    "rain1",
    "hbl",
    "sfctemp",
]
ALL_POINT_PARAMS = WIND_LEVEL_PARAMS + SURFACE_PARAMS


def fetch_app19(
    region: str,
    period: str,
    lat: float,
    lon: float,
    time_hhmm: str,
    params: List[str],
    timeout: int = 20,
) -> Dict[str, Optional[float]]:
    """Query app19.php and return metadata + parsed numeric parameter values."""
    query = urllib.parse.urlencode(
        {
            "region": region,
            "period": period,
            "lat": f"{lat:.6f}",
            "lon": f"{lon:.6f}",
            "time": time_hhmm,
            "type": " ".join(params),
        }
    )
    url = f"{APP19_URL}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "RASPlookup/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")

    return parse_app19_html(body)


def parse_app19_html(text: str) -> Dict[str, object]:
    """Extract Model, Valid date, Grid, and per-parameter values from app19 HTML."""
    out: Dict[str, object] = {"values": {}}
    clean = html.unescape(text)

    for key in ("Model", "Valid", "Grid"):
        m = re.search(rf"<td>{key}:</td>\s*<td>([^<]*)</td>", clean)
        if m:
            out[key.lower()] = m.group(1).strip()

    values: Dict[str, Optional[float]] = {}
    for m in re.finditer(
        r"Results\s*\(([^)]+)\)\s*</td>\s*<td><table><tr>.*?</tr><tr><td[^>]*>([^<]*)</td>",
        clean,
        re.DOTALL,
    ):
        name = m.group(1).strip()
        raw = m.group(2).strip()
        try:
            values[name] = float(raw)
        except ValueError:
            values[name] = None

    out["values"] = values
    return out


def angle_diff_deg(a: float, b: float) -> float:
    """Smallest angular difference between two compass bearings (0..180)."""
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def offset_latlon(
    lat: float, lon: float, east_km: float, north_km: float
) -> Tuple[float, float]:
    """Approximate lat/lon offset in km from a reference point."""
    dlat = north_km / 111.32
    dlon = east_km / (111.32 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def fmt_val(v: Optional[float], decimals: int = 0) -> str:
    if v is None:
        return "n/a"
    if decimals == 0:
        return f"{v:.0f}"
    return f"{v:.{decimals}f}"


def assess_hour(vals: Dict[str, Optional[float]]) -> Dict[str, object]:
    """Compute simple wave-likelihood heuristics for a single hour."""
    notes: List[str] = []
    score = 0

    w_vals = [vals.get(p) for p in PRESS_LEVELS]
    w_present = [abs(v) for v in w_vals if v is not None]
    peak_w = max(w_present) if w_present else 0.0

    spd950 = vals.get("press950wspd")
    spd850 = vals.get("press850wspd")
    spd700 = vals.get("press700wspd")
    spd500 = vals.get("press500wspd")

    dir950 = vals.get("press950wdir")
    dir850 = vals.get("press850wdir")
    dir700 = vals.get("press700wdir")

    # 1. Vertical velocity at Portmoak (ft/min)
    if peak_w >= 200:
        score += 3
        notes.append(f"strong vert vel ({peak_w:.0f} ft/min)")
    elif peak_w >= 100:
        score += 2
        notes.append(f"moderate vert vel ({peak_w:.0f} ft/min)")
    elif peak_w >= 50:
        score += 1
        notes.append(f"weak vert vel ({peak_w:.0f} ft/min)")

    # 2. Ridge/low-level wind speed (950/850 mb)
    low_spd = [s for s in (spd950, spd850) if s is not None]
    max_low_spd = max(low_spd) if low_spd else 0.0
    if max_low_spd >= 20:
        score += 2
        notes.append(f"good 950/850mb wind ({max_low_spd:.0f} kt)")
    elif max_low_spd >= 15:
        score += 1
        notes.append(f"marginal 950/850mb wind ({max_low_spd:.0f} kt)")
    else:
        notes.append(f"light 950/850mb wind ({max_low_spd:.0f} kt)")

    # 3. Wind speed increasing with height
    if spd950 is not None and spd700 is not None and spd700 - spd950 >= 10:
        score += 1
        notes.append("wind increases aloft (950->700mb)")
    elif spd850 is not None and spd500 is not None and spd500 - spd850 >= 15:
        score += 1
        notes.append("wind increases aloft (850->500mb)")

    # 4. Directional consistency through the wave layer (950-700 mb)
    if dir950 is not None and dir850 is not None and dir700 is not None:
        max_turn = max(
            angle_diff_deg(dir950, dir850),
            angle_diff_deg(dir850, dir700),
            angle_diff_deg(dir950, dir700),
        )
        if max_turn <= 30:
            score += 2
            notes.append(f"steady wind dir ({max_turn:.0f} deg veer)")
        elif max_turn <= 45:
            score += 1
            notes.append(f"moderate dir veer ({max_turn:.0f} deg)")
        else:
            notes.append(f"large dir veer ({max_turn:.0f} deg)")

    # 5. Flyability penalties
    rain = vals.get("rain1")
    if rain is not None and rain >= 1.0:
        score -= 2
        notes.append(f"rain {rain:.1f} mm/hr")
    elif rain is not None and rain >= 0.2:
        score -= 1
        notes.append(f"light rain {rain:.1f} mm/hr")

    sfc_spd = vals.get("sfcwindspd")
    if sfc_spd is not None and sfc_spd >= 25:
        score -= 1
        notes.append(f"strong sfc wind {sfc_spd:.0f} kt")

    return {"score": score, "peak_w": peak_w, "notes": notes}


def scan_nearby_wave(
    region: str, period: str, time_hhmm: str
) -> Tuple[float, float, str, float, float]:
    """Sample a small grid around Portmoak (km E/N) to catch nearby wave bars."""
    # Offsets in km (east, north): covers Ochils W, Bishop Hill, Lomond E, Strathearn N
    offsets = [
        (-15, 0),
        (-8, 0),
        (0, 0),
        (8, 0),
        (15, 0),
        (-8, 10),
        (0, 10),
        (8, 10),
        (-8, -10),
        (0, -10),
    ]
    best_abs = -1.0
    best = (0.0, 0.0, "press950", 0.0, 0.0)
    for east_km, north_km in offsets:
        lat, lon = offset_latlon(PORTMOAK_LAT, PORTMOAK_LON, east_km, north_km)
        data = fetch_app19(region, period, lat, lon, time_hhmm, PRESS_LEVELS)
        vals = data["values"]
        for p in PRESS_LEVELS:
            v = vals.get(p)
            if v is not None and abs(v) > best_abs:
                best_abs = abs(v)
                best = (east_km, north_km, p, v, best_abs)
    return best


def send_ntfy(
    topic: str,
    title: str,
    message: str,
    base_url: str = "https://ntfy.sh",
    token: Optional[str] = None,
    priority: str = "default",
    timeout: int = 15,
) -> None:
    """Send a push notification via ntfy."""
    url = f"{base_url.rstrip('/')}/{urllib.parse.quote(topic, safe='')}"
    headers = {
        "Title": title,
        "Priority": priority,
        "Tags": "airplane,wind_face",
        "Content-Type": "text/plain; charset=utf-8",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        url, data=message.encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check RASP forecast for wave likelihood at Portmoak."
    )
    parser.add_argument(
        "--region",
        default="UKGM",
        help="RASP region model (default: UKGM Scotland 2km; try UK2 or UK4)",
    )
    parser.add_argument(
        "--period",
        default="1",
        help="Day offset: '' for today, '1' for tomorrow (+1, default)",
    )
    parser.add_argument(
        "--hours",
        nargs="+",
        default=["0900", "1000", "1100", "1200", "1300", "1400", "1500"],
        help="Forecast hours (HHMM) to check",
    )
    parser.add_argument(
        "--scan-grid",
        action="store_true",
        help="Also scan a ~30km x 20km box around Portmoak at the best/midday hour",
    )
    parser.add_argument(
        "--ntfy-topic",
        default=os.environ.get("NTFY_TOPIC"),
        help="ntfy topic to push summary to (or set NTFY_TOPIC env var)",
    )
    parser.add_argument(
        "--ntfy-url",
        default=os.environ.get("NTFY_URL") or "https://ntfy.sh",
        help="ntfy server URL (default: https://ntfy.sh or NTFY_URL env var)",
    )
    parser.add_argument(
        "--ntfy-token",
        default=os.environ.get("NTFY_TOKEN") or None,
        help="Optional ntfy bearer token (or set NTFY_TOKEN env var)",
    )
    args = parser.parse_args()

    print(
        f"Portmoak ({PORTMOAK_LAT:.4f}, {PORTMOAK_LON:.4f}) | "
        f"Model: {args.region}{'+' + args.period if args.period else ''}"
    )
    print("-" * 92)
    print(
        f"{'Time':<6} {'950mb (w/spd/dir)':<18} {'850mb (w/spd/dir)':<18} "
        f"{'700mb (w/spd/dir)':<18} {'500mb (w/spd/dir)':<18}"
    )
    print("-" * 92)

    valid_date = None
    hourly_results = []

    for hhmm in args.hours:
        data = fetch_app19(
            args.region, args.period, PORTMOAK_LAT, PORTMOAK_LON, hhmm, ALL_POINT_PARAMS
        )
        valid_date = valid_date or data.get("valid")
        vals = data["values"]
        assess = assess_hour(vals)
        hourly_results.append((hhmm, vals, assess))

        cols = []
        for p in PRESS_LEVELS:
            w = fmt_val(vals.get(p))
            s = fmt_val(vals.get(f"{p}wspd"))
            d = fmt_val(vals.get(f"{p}wdir"))
            cols.append(f"{w:>4} / {s:>2}kt / {d:>3}")
        print(f"{hhmm:<6} {cols[0]:<18} {cols[1]:<18} {cols[2]:<18} {cols[3]:<18}")

    print("-" * 92)
    if valid_date:
        print(f"Valid date: {valid_date}  |  Vertical velocity units: ft/min (RASP fixed scale)")
    print()
    print(f"{'Time':<6} {'SfcWind':<11} {'BLWind':<11} {'BLShear':<8} {'BLCld%':<7} {'Rain':<7} {'Score':<6} Notes")
    print("-" * 92)
    for hhmm, vals, assess in hourly_results:
        sw = f"{fmt_val(vals.get('sfcwindspd'))}kt/{fmt_val(vals.get('sfcwinddir'))}"
        bw = f"{fmt_val(vals.get('blwindspd'))}kt/{fmt_val(vals.get('blwinddir'))}"
        bsh = fmt_val(vals.get("blwindshear"))
        cld = fmt_val(vals.get("blcloudpct"))
        rn = fmt_val(vals.get("rain1"), 1)
        notes = "; ".join(assess["notes"])
        print(f"{hhmm:<6} {sw:<11} {bw:<11} {bsh:<8} {cld:<7} {rn:<7} {assess['score']:<6} {notes}")

    best_hhmm, best_vals, best_assess = max(
        hourly_results, key=lambda item: (item[2]["score"], item[2]["peak_w"])
    )

    nearby_peak_abs = 0.0
    nearby_summary = ""
    if args.scan_grid:
        print()
        print(f"Scanning ~30km x 20km grid around Portmoak at {best_hhmm}...")
        e_km, n_km, lvl, signed_w, abs_w = scan_nearby_wave(
            args.region, args.period, best_hhmm
        )
        nearby_peak_abs = abs_w
        dir_label = f"{e_km:+.0f}km E, {n_km:+.0f}km N"
        nearby_summary = (
            f"Nearby peak ({best_hhmm}): {signed_w:+.0f} ft/min on {lvl} ({dir_label})"
        )
        print(
            f"Strongest nearby vertical velocity at {best_hhmm}: "
            f"{signed_w:+.0f} ft/min on {lvl} ({dir_label} of Portmoak)"
        )

    print()
    max_score = max(h[2]["score"] for h in hourly_results)
    if max_score >= 6 or nearby_peak_abs >= 250:
        short_verdict = "LIKELY"
        priority = "high"
        verdict = "LIKELY — good wave indicators present; verify with Skew-T/sounding & Met Office."
    elif max_score >= 4 or nearby_peak_abs >= 120:
        short_verdict = "POSSIBLE"
        priority = "default"
        verdict = "POSSIBLE / MARGINAL — some wave signals; check full maps and soundings."
    else:
        short_verdict = "UNLIKELY"
        priority = "low"
        verdict = "UNLIKELY — weak wind, shear, or vertical-velocity signals on RASP."

    print(f"Heuristic verdict (best hour {best_hhmm}, score {max_score}): {verdict}")
    print(
        "Note: Vertical velocity is ft/min. Point checks are a quick screen—"
        "always cross-check RASP maps, soundings (Scorer parameter/stability), "
        "wind/rain, and official weather briefings before flying."
    )

    if args.ntfy_topic:
        model_label = f"{args.region}{'+' + args.period if args.period else ''}"
        date_label = valid_date or model_label
        title = f"Portmoak wave ({date_label}): {short_verdict}"
        lines = [
            f"{model_label} valid {date_label} | best hr {best_hhmm} (score {max_score})",
            verdict,
            (
                f"At {best_hhmm}: "
                f"950={fmt_val(best_vals.get('press950'))}ft/m {fmt_val(best_vals.get('press950wspd'))}kt/{fmt_val(best_vals.get('press950wdir'))} | "
                f"850={fmt_val(best_vals.get('press850'))}ft/m {fmt_val(best_vals.get('press850wspd'))}kt/{fmt_val(best_vals.get('press850wdir'))} | "
                f"700={fmt_val(best_vals.get('press700'))}ft/m {fmt_val(best_vals.get('press700wspd'))}kt/{fmt_val(best_vals.get('press700wdir'))} | "
                f"500={fmt_val(best_vals.get('press500'))}ft/m {fmt_val(best_vals.get('press500wspd'))}kt/{fmt_val(best_vals.get('press500wdir'))}"
            ),
            (
                f"Sfc {fmt_val(best_vals.get('sfcwindspd'))}kt/{fmt_val(best_vals.get('sfcwinddir'))} | "
                f"BL cld {fmt_val(best_vals.get('blcloudpct'))}% | "
                f"Rain {fmt_val(best_vals.get('rain1'), 1)} mm/hr"
            ),
        ]
        if nearby_summary:
            lines.append(nearby_summary)
        send_ntfy(
            topic=args.ntfy_topic,
            title=title,
            message="\n".join(lines),
            base_url=args.ntfy_url,
            token=args.ntfy_token,
            priority=priority,
        )
        print(f"Sent ntfy notification to {args.ntfy_url.rstrip('/')}/{args.ntfy_topic}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
