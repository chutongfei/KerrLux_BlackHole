#!/usr/bin/env python3
"""Measure the v3 reference PNG using its emitted sRGB code values."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess

def luma(r, g, b):
    return 2126*r + 7152*g + 722*b

def rgb(data):
    return zip(data[::3], data[1::3], data[2::3])

def read_rgb(path, vf, expected):
    filters = ["-vf", vf] if vf is not None else []
    data = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), *filters, "-frames:v", "1",
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], stdout=subprocess.PIPE, check=True).stdout
    if len(data) != expected: raise ValueError("reference PNG geometry does not match the audit canvas")
    return data

def corner(data, width, x0):
    starts = ((y*width+x0)*3 for y in range(80))
    pixels = list(rgb(b"".join(data[start:start+360] for start in starts)))
    medians = [median(ch) for ch in zip(*pixels)]
    count = sum(luma(*pixel)>400000 for pixel in pixels)
    fraction = count / len(pixels)
    return dict(median_rgb=medians, bright_count=count, bright_fraction=fraction,
                passed=all(a<b for a,b in zip(medians, (20,12,30))) and .0015<fraction<.012)

def disk_tones(data):
    bands = [[0]*4 for _ in range(2)]
    for r, g, b in rgb(data):
        if r < 45 and g < 45 and b < 45: continue
        light = luma(r, g, b)
        if 450000 <= light < 1900000:
            band = bands[light >= 1100000]
            band[0] += r; band[1] += g; band[2] += b; band[3] += 1
    result = []
    for i, (r, g, b, n) in enumerate(bands):
        mean = [v/n for v in (r,g,b)] if n else [0.,0.,0.]
        rg,rb = r/max(1,g), r/max(1,b)
        ok = ((mean[0]>125 and rg>2.1 and rb>4.5) if i==0
              else (mean[0]>195 and 1.5<rg<2.3))
        result.append(dict(luma_interval=([45,110],[110,190])[i], count=n,
                           mean_rgb=mean, r_over_g=rg, r_over_b=rb, passed=ok))
    return result

def gap_profiles(data, width, height):
    """Sample vertical cuts from the upper disk through the photon ring."""
    def cut(low, high):
        return range(round(low*height/432), round(high*height/432))

    result = []
    for column in (372,384,400,420):
        x, half = round(column*width/768), max(1, width//1600)
        profile = {y: median(luma(*pixel)/10000 for pixel in rgb(
            data[(y*width+x-half)*3:(y*width+x+half+1)*3])) for y in cut(120,162)}
        ring_y = max(cut(140,149), key=profile.__getitem__)
        valley = range(max(round(133*height/432),ring_y-round(9*height/432)), ring_y-max(1,round(2*height/432)))
        disk = median(profile[y] for y in cut(122,132))
        gap = min(profile[y] for y in valley)
        ring = profile[ring_y]
        shadow = median(profile[y] for y in cut(153,159))
        result.append(dict(x=x, ring_y=ring_y, disk_luma=disk, gap_luma=gap, ring_luma=ring, shadow_luma=shadow,
                           passed=disk>30 and gap<22 and ring>30 and ring>2.5*gap and shadow<8))
    return result

def audit(path, width, height):
    raw = read_rgb(path, None, width*height*3)
    if width < 240 or height < 160:
        raise ValueError("reference PNG geometry does not match the audit canvas")
    corners = {name: corner(raw,width,x) for name,x in (("top_left",0),("top_right",width-120))}
    tones = disk_tones(raw)
    source = Path(__file__).with_name("kerr.cu").read_text()
    periods = sorted(set(int(n) for n in re.findall(r"\bnoise<(\d+)>", source)))
    seam = bool(periods) and all(n>0 and not n&(n-1) for n in periods)
    profiles = gap_profiles(raw,width,height)
    checks = dict(dark_sky=all(c["passed"] for c in corners.values()),
                  fiery_tones=all(t["passed"] for t in tones), seam=seam,
                  photon_gap=sum(p["passed"] for p in profiles)>=3)
    return dict(image=path.name, resolution=[width,height], corners=corners, disk_tones=tones,
                noise_base_periods=periods, photon_gap_profiles=profiles, checks=checks,
                all_pass=all(checks.values()))

def audit_cli(function, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("image", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    args = parser.parse_args()
    results = function(args.image, args.width, args.height)
    print(json.dumps(results, indent=2))
    raise SystemExit(not results["all_pass"])

if __name__ == "__main__": audit_cli(audit, __doc__)
