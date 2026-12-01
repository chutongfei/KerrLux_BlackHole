#!/usr/bin/env python3
"""Configure and run the native CUDA KerrLux renderer (zero-purple Planckian & certified edition)."""
import argparse, ctypes as c, hashlib, json, math, os, re, subprocess, sys, time, tomllib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PARAMETERS = {
    'mass_solar': (6.5e9, 3, 1e11), 'spin': (0.94, -0.999, 0.999),
    'horizon_epsilon': (0.001, 1e-05, 0.05), 'disk_orbit_sense': (1,),
    'accretion_rate_edd': (0.05, 1e-06, 2), 'temp_mode': ('visual_kelvin',),
    'temp_peak_kelvin': (2250.0, 1500, 35000), 'r_in_rg': (0.0, 0, 20), 'r_out_rg': (85.0, 8, 200),
    'opening_angle_h_over_r': (0.035, 0, 0.25), 'disk_flare_index': (1.125, 0.8, 1.5),
    'optical_depth_tau0': (2.8, 0, 50), 'surface_density_slope': (1.5, 0, 3.5),
    'plunge_emission_frac': (0.18, 0, 1.0), 'turbulence_contrast': (0.72, 0, 1),
    'kepler_winding_time': (175.0, 0, 400), 'fbm_octaves': (6,), 'hotspot_enable': (False,),
    'hotspot_coords_rg_deg': ([7.5, 45.0, 1.2],), 'hotspot_temp_boost': (1.65, 1, 4),
    'camera_r_rg': (45.0, 1.5, 1000), 'camera_inclination_deg': (81.5, 0, 90),
    'camera_azimuth_deg': (0.0, 0, 360), 'camera_roll_deg': (-12.0, -180, 180),
    'camera_fov_deg': (38.0, 5, 120), 'observer_beta_vec': ([0.0, 0.0, 0.0],),
    'doppler_beaming_power': (4.0, 0, 5), 'spectral_shift_power': (1.0, 0, 2), 'starmap_hdr_path': ('',),
    'starmap_euler_deg': ([25.0, -35.0, 10.0],), 'star_exposure_scale': (1.2, 0, 20),
    'resolution': ([7680, 4320],), 'gpu_devices': ([0, 1],), 'spp_min_max': ([16, 192],),
    'escape_radius_rg': (150.0, 50, 1000), 'aperture_type': ('hexagonal',), 'airy_psf_mix': (0.04, 0, 0.3),
    'exposure_ev': (0.0, -10, 10), 'tonemap_operator': ('filmic_chroma',),
    'integrator_precision': ('mixed',), 'white_balance_kelvin': (6500.0, 3500, 12000),
    'temp_falloff_power': (1.0, 0.35, 1.25), 'auto_exposure': (True,), 'exact_subrays': (False,),
    'auto_exposure_percentile': (98.6, 1, 100), 'asinh_softness': (14.0, 2, 80),
    'asinh_white_point': (16.0, 0.1, 128), 'highlight_core_whiten': (0.18, 0, 0.8),
    'star_density_scale': (1.0, 0.1, 5), 'star_color_diversity': (1.0, 0, 2),
    'galactic_band_scale': (0.0, 0, 4), 'lens_target_type': ('bright_star',),
    'lens_target_offset_deg': ([0.09, 0.04],), 'lens_target_radius_deg': (0.012, 0.001, 3),
    'lens_target_flux': (1.15, 0, 30), 'lens_target_kelvin': (11500.0, 2200, 30000),
    'returning_rad_frac': (0.13, 0, 1), 'vertical_cool': (0.62, 0, 1), 'extinction_slope': (1.8, 0, 4),
    'nir_band_mix': (0.16, 0, 1), 'toe_power': (1.13, 0.5, 4), 'chroma_gamma': (1.14, 0.5, 4),
    'highlight_whiten': (0.62, 0, 1), 'core_h_over_r': (0.0032, 0, 0.02), 'wind_h_over_r': (0.025, 0, 0.12),
    'r_scale_rg': (26.0, 8, 120), 'zonal_strength': (2.7, 0, 5), 'chromosphere_mix': (0.0, 0, 0.35),
    'camera_pan_xy': ([-0.055, -0.015],),
}
DEFAULTS = {k: v[0] for k, v in PARAMETERS.items()}
SCALARS = [(k, *v[1:]) for k, v in PARAMETERS.items() if len(v) == 3]
PAIR_LIMITS = {"resolution": (1, 16384), "spp_min_max": (1, 4096), "gpu_devices": (0, 31)}
VECTORS = {k: len(v) for k, v in DEFAULTS.items() if isinstance(v, list) and k not in PAIR_LIMITS}
DOUBLE_FIELDS = [k for k, v in PARAMETERS.items() if len(v) == 3 or k in VECTORS]
ENUMS = dict(temp_mode=("visual_kelvin","physical"),integrator_precision=("mixed","fp32","fp64"),
             aperture_type=("none","circular","hexagonal","newtonian_4vane"),
             tonemap_operator=("lupton_asinh","aces_lum","agx","none","filmic_chroma"),
             lens_target_type=("none","star_cluster","bright_star","emission_nebula","twin_quasar"))
class Settings(c.Structure):
    _fields_ = [(k, c.c_double * VECTORS[k] if k in VECTORS else c.c_double) for k in DOUBLE_FIELDS] + [
        (k, c.c_int) for k in ("auto_exposure", "lens_target_type", "exact_subrays", "disk_orbit_sense",
                               "temp_mode", "fbm_octaves", "hotspot_enable", "width", "height",
                               "spp_min", "spp_max", "aperture_type", "tonemap_operator", "integrator_precision")]
class Report(c.Structure):
    _fields_ = [("seconds", c.c_double), ("peak_mib", c.c_double), ("samples", c.c_ulonglong),
                ("unresolved", c.c_ulonglong), ("critical_pixels", c.c_ulonglong), ("geodesics", c.c_ulonglong), ("retried", c.c_ulonglong)]
class DisplayReport(c.Structure):
    _fields_ = [("percentile", c.c_double), ("gain", c.c_double), ("white_fraction", c.c_double)]
def number(v): return type(v) in (int, float) and math.isfinite(v)
def read_config(p): return (tomllib.loads if p.suffix==".toml" else json.loads)(p.read_text(encoding="utf-8"))
def cli_overrides(args):
    out = {}
    for entry in args.set:
        k, eq, val = entry.partition("=")
        if not eq: raise ValueError("--set expects KEY=JSON")
        try: out[k] = json.loads(val)
        except json.JSONDecodeError: out[k] = val
    return out
def geometry(cfg):
    a = cfg["spin"] * cfg["disk_orbit_sense"]
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = math.sqrt(3 * a * a + z1 * z1)
    return 1 + math.sqrt(1 - a * a), 3 + z2 - math.copysign(math.sqrt(max(0, (3 - z1) * (3 + z1 + 2 * z2))), a)
def load_settings(overrides):
    cfg = DEFAULTS | overrides
    if cfg.get("lens_target_type") == "stellar_galaxy": cfg["lens_target_type"] = "emission_nebula"
    if cfg.get("tonemap_operator") == "aces": cfg["tonemap_operator"] = "aces_lum"
    unknown = cfg.keys() - DEFAULTS.keys()
    if unknown: raise ValueError("unknown settings " + ", ".join(sorted(unknown)))
    for k, lo_v, hi_v in SCALARS:
        if not number(cfg[k]) or not lo_v <= cfg[k] <= hi_v: raise ValueError(f"{k} must be within [{lo_v}, {hi_v}]")
    for k, ln in VECTORS.items():
        if not isinstance(cfg[k], list) or len(cfg[k]) != ln or not all(map(number, cfg[k])): raise ValueError(f"invalid {k}")
    for k, choices in ENUMS.items():
        if cfg[k] not in choices: raise ValueError(f"{k} must be one of {choices}")
    for k, (lo_v, hi_v) in PAIR_LIMITS.items():
        vals, lens = cfg[k], ((1, 2) if k == "gpu_devices" else (2,))
        if not isinstance(vals, list) or len(vals) not in lens or any(type(v) is not int or not lo_v <= v <= hi_v for v in vals):
            raise ValueError(f"invalid {k}")
    orbit = cfg["disk_orbit_sense"]
    if type(orbit) is not int or orbit not in (-1,1): raise ValueError("disk_orbit_sense must be -1 or 1")
    rh, stable = geometry(cfg)
    rin, rout = cfg["r_in_rg"], cfg["r_out_rg"]
    if (type(cfg["fbm_octaves"]) is not int or not 1 <= cfg["fbm_octaves"] <= 10
            or any(type(cfg[k]) is not bool for k in ("auto_exposure", "exact_subrays", "hotspot_enable"))
            or any(abs(x)>10 for x in cfg["lens_target_offset_deg"]) or any(abs(x)>.5 for x in cfg["camera_pan_xy"])
            or not isinstance(cfg["starmap_hdr_path"], str) or 0<cfg["core_h_over_r"]<.0005
            or cfg["hotspot_coords_rg_deg"][2]<=0 or math.hypot(*cfg["observer_beta_vec"])>=.99
            or cfg["camera_r_rg"] < 1.5 * rh or (rin != 0 and rin < rh) or rout <= max(rin, stable)
            or cfg["spp_min_max"][0] > cfg["spp_min_max"][1] or len(set(cfg["gpu_devices"])) != len(cfg["gpu_devices"])):
        raise ValueError("invalid camera, disk geometry, sample order, device list, or sky path")
    sizes = dict(zip(("width", "height", "spp_min", "spp_max"), (*cfg["resolution"], *cfg["spp_min_max"])))
    native = cfg | sizes | {k: opts.index(cfg[k]) for k, opts in ENUMS.items()}
    return Settings(*(kind(*native[k]) if k in VECTORS else native[k] for k, kind in Settings._fields_)), cfg
def load_library():
    lib = c.CDLL(str(ROOT / "build/libkerr.so"))
    p = c.POINTER
    lib.kerr_settings_size.restype = c.c_size_t
    if lib.kerr_settings_size()!=c.sizeof(Settings): raise RuntimeError("renderer settings ABI mismatch, rebuild with ./build.sh")
    lib.sky_read.argtypes, lib.sky_read.restype = [c.c_char_p, p(c.c_int), p(c.c_int)], c.c_void_p
    lib.sky_free.argtypes, lib.sky_free.restype = [c.c_void_p], None
    lib.kerr_render.argtypes = [p(Settings), p(c.c_int), c.c_int, c.c_void_p, c.c_int, c.c_int, p(c.c_float), p(Report), c.c_int]
    lib.kerr_physics.argtypes = [p(Settings), c.c_int]
    lib.kerr_benchmark.argtypes = [p(Settings), p(c.c_int)]
    lib.kerr_optics.argtypes = [p(Settings), c.c_int, p(c.c_float), p(c.c_double)]
    lib.save_exr.argtypes = [c.c_char_p, p(c.c_float), c.c_int, c.c_int]
    lib.save_display.argtypes = [c.c_char_p, c.c_char_p, p(c.c_float), c.c_int, c.c_int, c.c_int, c.c_double, c.c_int, *[c.c_double] * 7, p(DisplayReport)]
    return lib
def get_sky(lib, cache, cfg):
    if not cfg["starmap_hdr_path"] or not cfg["star_exposure_scale"]: return None, 0, 0
    path = (ROOT / cfg["starmap_hdr_path"]).resolve()
    if path not in cache:
        w, h = c.c_int(), c.c_int()
        sky = lib.sky_read(os.fsencode(path), c.byref(w), c.byref(h))
        if not sky: raise RuntimeError(f"failed to load {path}")
        cache[path] = sky, w.value, h.value
    return cache[path]
def sync_file(p):
    with p.open("rb") as s: os.fsync(s.fileno())
def write_json(path, value):
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    sync_file(pending); pending.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
def render_one(lib, cache, settings, cfg, output, audit_frame=False):
    t0, (w,h) = time.perf_counter(), cfg["resolution"]
    devs = (c.c_int * len(cfg["gpu_devices"]))(*cfg["gpu_devices"])
    rgb = (c.c_float * (w * h * 3))()
    sky, sw, sh = get_sky(lib, cache, cfg)
    rep = Report()
    if lib.kerr_render(c.byref(settings), devs, len(devs), sky, sw, sh, rgb, c.byref(rep), 1): raise RuntimeError("CUDA rendering failed")
    print(f"Tracing: {rep.seconds:.2f}s, {rep.samples:,} rays, {rep.samples/(w*h):.2f} spp, critical pixels {rep.critical_pixels:,}, "
          f"independent geodesics {rep.geodesics:,}, FP64 retries {rep.retried:,}, unresolved {rep.unresolved:,}", flush=True)
    if rep.unresolved: raise RuntimeError("unresolved geodesics")
    opt_pk, t_opt = c.c_double(), time.perf_counter()
    if lib.kerr_optics(c.byref(settings), devs[0], rgb, c.byref(opt_pk)): raise RuntimeError("diffraction convolution failed")
    opt_sec = time.perf_counter() - t_opt
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {ext: output.parent / f"{output.name}.{ext}" for ext in ("exr", "png", "jpg")}
    pend = {k: p.with_suffix(p.suffix + ".part") for k, p in files.items()}
    if lib.save_exr(os.fsencode(pend["exr"]), rgb, w, h): raise RuntimeError("EXR export failed")
    disp = DisplayReport()
    if lib.save_display(os.fsencode(pend["png"]), os.fsencode(pend["jpg"]), rgb, w, h, settings.tonemap_operator,
                        settings.exposure_ev, settings.auto_exposure, settings.auto_exposure_percentile,
                        settings.asinh_softness, settings.asinh_white_point, settings.highlight_core_whiten,
                        settings.toe_power, settings.chroma_gamma, settings.highlight_whiten, c.byref(disp)):
        raise RuntimeError("PNG/JPG export failed")
    colors = {}
    if audit_frame:
        from audit_v4 import audit
        reference = output.name=="01_reference_closeup_maelstrom" and (w,h)==(7680,4320)
        report = audit(pend["png"],w,h,reference)
        report["image"] = files["png"].name
        sidecar = "01_reference_audit.json" if reference else f"{output.name}_audit.json"
        if not report["checks"]["zero_purple_artifacts"]:
            rejected = output.parent / f"{output.name}_rejected_audit.json"
            write_json(rejected, report)
            raise RuntimeError(f"zero_purple_artifacts failed for {output.name}; see {rejected}")
        colors = dict(audit_file=sidecar,purple_pixel_fraction=report["purple_pixel_fraction"],
                      purple_reference_fraction=report["purple_reference_fraction"])
    for p in pend.values(): sync_file(p)
    for k, p in pend.items(): p.replace(files[k])
    if audit_frame: write_json(output.parent / sidecar,report)
    rh, isco = geometry(cfg)
    rec = dict(id=output.name, parameters=cfg, files={k: p.name for k, p in files.items()}, horizon_rg=rh, isco_rg=isco,
               seconds=round(time.perf_counter() - t0, 3), trace_seconds=round(rep.seconds, 3), optics_seconds=round(opt_sec, 3),
               samples=rep.samples, mean_spp=rep.samples / (w * h), unresolved=rep.unresolved, critical_pixels=rep.critical_pixels,
               geodesics=rep.geodesics, fp64_pixel_retries=rep.retried, peak_mib=max(rep.peak_mib, opt_pk.value),
               trace_peak_mib=rep.peak_mib, optics_peak_mib=opt_pk.value, exposure_value_percentile=disp.percentile,
               exposure_gain=disp.gain, white_fraction=disp.white_fraction,
               einstein_angle_deg=math.degrees(math.sqrt(4/settings.camera_r_rg)), file_bytes={k:p.stat().st_size for k,p in files.items()}, **colors)
    print("FRAME " + json.dumps({k: v for k, v in rec.items() if k != "parameters"}, ensure_ascii=False), flush=True)
    return rec
def committed(previous,cfg,root,sid,digest):
    if not previous or previous.get("parameters")!=cfg or previous.get("renderer_sha256")!=digest: return False
    try:
        if previous["audit_file"] not in (f"{sid}_audit.json", "01_reference_audit.json"): return False
        audit = json.loads((root / previous["audit_file"]).read_text())
        return (audit["image"]==f"{sid}.png" and audit["resolution"]==cfg["resolution"] and audit["checks"]["zero_purple_artifacts"]
                and all(audit[k]==previous[k] and 0<=audit[k]<.0005 for k in ("purple_pixel_fraction","purple_reference_fraction"))
                and all(previous["files"][k]==f"{sid}.{k}" and (root/f"{sid}.{k}").stat().st_size==previous["file_bytes"][k]
                        for k in ("png","jpg","exr")))
    except (OSError,KeyError,ValueError,TypeError): return False
def run_batch(lib, cache, args, overrides):
    suite = read_config(args.batch)
    shared, shots = suite.get("defaults",{}), {}
    for shot in suite["shots"]:
        sid = shot["id"]
        if not isinstance(sid,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",sid) or sid in shots:
            raise ValueError(f"invalid or repeated shot ID {sid}")
        shots[sid] = load_settings(shared | {k:v for k,v in shot.items() if k!="id"} | overrides)
    if args.only and args.only not in shots: raise ValueError(f"unknown shot ID {args.only}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.json"
    records = {r["id"]: r for r in json.loads(manifest.read_text())["shots"]} if manifest.exists() else {}
    digest = hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
    for idx, (sid, (settings, cfg)) in enumerate(shots.items(), 1):
        if args.only and sid != args.only: continue
        if args.resume and committed(records.get(sid),cfg,args.output_dir,sid,digest):
            print(f"[{idx}/{len(shots)}] complete: {sid}", flush=True); continue
        print(f"[{idx}/{len(shots)}] rendering: {sid}", flush=True)
        records[sid] = render_one(lib,cache,settings,cfg,args.output_dir/sid,audit_frame=True) | {"renderer_sha256":digest}
        write_json(manifest,{"shots":[records[k] for k in shots if k in records]})
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path); ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    ap.add_argument("--output", type=Path, default=ROOT / "output/kerr_8k")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output/suite_16_final")
    ap.add_argument("--only"); ap.add_argument("--resume", action="store_true")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--batch", type=Path); m.add_argument("--self-test", action="store_true"); m.add_argument("--physics-test", action="store_true")
    args = ap.parse_args(); cache, status = {}, 0
    try:
        if not args.batch and (args.only or args.resume): raise ValueError("--only and --resume require --batch")
        if args.batch and args.config: raise ValueError("--batch already supplies its configuration")
        lib = load_library(); ov = cli_overrides(args)
        if args.batch: run_batch(lib, cache, args, ov)
        else:
            settings, cfg = load_settings((read_config(args.config) if args.config else {}) | ov)
            devs = (c.c_int * len(cfg["gpu_devices"]))(*cfg["gpu_devices"])
            if args.self_test or args.physics_test:
                if args.self_test and len(devs)!=2: raise ValueError("--self-test requires two configured GPUs")
                status = lib.kerr_physics(c.byref(settings), devs[0])
                if args.self_test: status |= lib.kerr_benchmark(c.byref(settings), devs)
            else: render_one(lib, cache, settings, cfg, args.output)
    except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError,subprocess.SubprocessError) as error:
        print(error,file=sys.stderr); status = 1
    finally:
        for sky, _, _ in cache.values(): lib.sky_free(sky)
    return int(status != 0)
if __name__ == "__main__": sys.exit(main())
