#!/usr/bin/env python3
"""Measure the v4 reference's sharpness, natural edge and color."""
from statistics import median
from audit_v3 import audit_cli, luma, read_rgb, rgb

WIDTH, HEIGHT = 1024, 576

def audit(path, width, height):
    data = read_rgb(path, "scale=1024:576:flags=lanczos,format=rgb24", WIDTH*HEIGHT*3)
    left = read_rgb(path, "crop=1:ih:0:0,format=rgb24", height*3)
    levels, dark = [], []
    red, gold, white = 0,0,0
    for r, g, b in rgb(data):
        light = luma(r, g, b)/10000
        levels.append(light)
        if 15 <= light < 45: dark.append((r, g, b))
        red += (45<=light<120 and r>1.8*g and r>1.6*b)
        gold += (90<=light<175 and r>1.25*g and r>1.3*b)
        white += (light>=155 and r>=g>=b>=100)
    vertical_delta = sum(abs(b-a) for a,b in zip(levels,levels[WIDTH:]))/(WIDTH*(HEIGHT-1))
    edge_peak = max(luma(*pixel)/10000 for pixel in rgb(left))
    warm_edge_rows = sum(r>g and r>b and luma(r,g,b)>800000 for r,g,b in rgb(left))
    corners = {name: median(levels[y*WIDTH+x0+x] for y in range(80) for x in range(120))
               for name,x0 in (("top_left",0),("top_right",WIDTH-120))}
    dark_rgb = [sum(chan)/len(dark) for chan in zip(*dark)] if dark else [0,0,0]
    checks = dict(sharpness=vertical_delta>2.30, natural_edge=edge_peak>80 and warm_edge_rows>0,
                  fiery_color=dark_rgb[0]>45 and 10<=dark_rgb[2]<=42 and all((red,gold,white))
                  and all(value<15 for value in corners.values()))
    return dict(image=path.name, resolution=[width,height], sharpness_size=[WIDTH,HEIGHT],
                vertical_luma_delta_mean=vertical_delta, native_left_peak_luma=edge_peak,
                native_left_warm_rows_above_80=warm_edge_rows, dark_luma_interval=[15,45],
                dark_count=len(dark), dark_mean_rgb=dark_rgb, dark_corner_luma= corners,
                bright_palette_counts=dict(red=red,gold=gold,rose_white=white),
                checks=checks, all_pass=all(checks.values()))

if __name__ == "__main__": audit_cli(audit, __doc__)
