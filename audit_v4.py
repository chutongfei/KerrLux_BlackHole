#!/usr/bin/env python3
import argparse, json, subprocess
from pathlib import Path
from statistics import median
WIDTH, HEIGHT, PURPLE_LIMIT = 1024, 576, .0005
def luma(r,g,b): return 2126*r+7152*g+722*b
def purple(rgb):
    r,g,b = rgb
    return 100*b>118*g and 100*r>118*g and luma(r,g,b)>=180000
def pixels(path,width,height,filter_=None):
    options = ["-vf",filter_] if filter_ else []
    cmd = ["ffmpeg","-nostdin","-v","error","-i",str(path),*options,"-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    total = 0
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as process:
        while block := process.stdout.read(3*width*32):
            total += len(block)
            yield from zip(block[::3],block[1::3],block[2::3])
        if process.wait() or total!=width*height*3: raise ValueError(f"invalid audit canvas for {path}")
def audit(path,width,height,reference=True):
    native = sum(map(purple,pixels(path,width,height)))
    sample = pixels(path,WIDTH,HEIGHT,"scale=1024:576:flags=lanczos,format=rgb24")
    sample = list(sample) if reference else sample
    standardized = sum(map(purple,sample))
    nf,sf = native/(width*height),standardized/(WIDTH*HEIGHT)
    passed = max(nf,sf)<PURPLE_LIMIT
    checks = dict(zero_purple_artifacts=passed)
    report = dict(image=path.name,resolution=[width,height],purple_pixel_fraction=nf,purple_reference_fraction=sf,
                  purple_pixel_count=native,purple_reference_count=standardized,checks=checks,all_pass=passed)
    if not reference: return report
    levels = [luma(*px)/10000 for px in sample]
    dark = [px for px,y in zip(sample,levels) if 15<=y<45]
    dark_rgb = [sum(ch)/len(dark) for ch in zip(*dark)] if dark else [0,0,0]
    red,gold,white = 0,0,0
    for (r,g,b),y in zip(sample,levels):
        red += 45<=y<120 and r>1.8*g and r>1.6*b
        gold += 90<=y<175 and r>1.25*g and r>1.3*b
        white += y>=155 and r>=g>=b>=100
    delta = sum(abs(b-a) for a,b in zip(levels,levels[WIDTH:]))/(WIDTH*(HEIGHT-1))
    left = list(pixels(path,1,height,"crop=1:ih:0:0,format=rgb24"))
    peak = max(luma(*px)/10000 for px in left)
    warm = sum(r>g and r>b and luma(r,g,b)>800000 for r,g,b in left)
    corners = {name: median(levels[y*WIDTH+x0+x] for y in range(80) for x in range(120))
               for name,x0 in (("top_left",0),("top_right",WIDTH-120))}
    checks.update(sharpness=delta>2.30,natural_edge=peak>80 and warm>0,
                  fiery_color=dark_rgb[0]>45 and 1<=dark_rgb[2]<=36 and min(red,gold,white)>0 and max(corners.values())<15)
    return report | dict(reference_all_pass=all(checks.values()),vertical_luma_delta_mean=delta,dark_mean_rgb=dark_rgb,
                         dark_corner_luma=corners,native_left_peak_luma=peak,native_left_warm_rows_above_80=warm,
                         bright_palette_counts=dict(red=red,gold=gold,white=white))
if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Measure native and standardized purple pixel fractions.")
    parser.add_argument("image",type=Path)
    for dimension in ("width","height"): parser.add_argument(dimension,type=int)
    args=parser.parse_args()
    report=audit(args.image,args.width,args.height)
    print(json.dumps(report,indent=2))
    raise SystemExit(not report["all_pass"])
