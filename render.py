#!/usr/bin/env python3
"""Configure and run the native CUDA Kerr renderer."""
import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parent
PARAMETERS = {
    'mass_solar': (6.5e9, 3, 1e11), 'spin': (0.94, -0.999, 0.999),
    'horizon_epsilon': (0.001, 1e-05, 0.05), 'disk_orbit_sense': (1,),
    'accretion_rate_edd': (0.05, 1e-06, 2), 'temp_mode': ('visual_kelvin',),
    'temp_peak_kelvin': (2250.0, 1500, 35000), 'r_in_rg': (0.0, 0, 20), 'r_out_rg': (85.0, 8, 200),
    'opening_angle_h_over_r': (0.035, 0, 0.25), 'disk_flare_index': (1.125, 0.8, 1.5),
    'optical_depth_tau0': (2.8, 0.05, 50), 'surface_density_slope': (1.5, 0, 3.5),
    'plunge_emission_frac': (0.0, 0, 0.5), 'turbulence_contrast': (0.72, 0, 1),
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
    'galactic_band_scale': (1.0, 0, 4), 'lens_target_type': ('bright_star',),
    'lens_target_offset_deg': ([0.09, 0.04],), 'lens_target_radius_deg': (0.012, 0.001, 3),
    'lens_target_flux': (1.15, 0, 30), 'lens_target_kelvin': (11500.0, 2200, 30000),
    'returning_rad_frac': (0.13, 0, 1), 'vertical_cool': (0.62, 0, 1), 'extinction_slope': (1.8, 0, 4),
    'nir_band_mix': (0.16, 0, 1), 'toe_power': (1.13, 0.5, 4), 'chroma_gamma': (1.3, 0.5, 4),
    'highlight_whiten': (0.62, 0, 1), 'core_h_over_r': (0.0032, 0, 0.02), 'wind_h_over_r': (0.025, 0, 0.12),
    'r_scale_rg': (26.0, 8, 120), 'zonal_strength': (2.7, 0, 5), 'chromosphere_mix': (0.075, 0, 0.35),
    'camera_pan_xy': ([-0.055, -0.015],),
}
DEFAULTS = {key: spec[0] for key, spec in PARAMETERS.items()}
SCALARS = [(key, *spec[1:]) for key, spec in PARAMETERS.items() if len(spec) == 3]
PAIR_LIMITS = {"resolution": (1, 16384), "spp_min_max": (1, 4096), "gpu_devices": (0, 31)}
VECTORS = {key: len(value) for key, value in DEFAULTS.items() if isinstance(value, list) and key not in PAIR_LIMITS}
DOUBLE_FIELDS = [key for key, spec in PARAMETERS.items() if len(spec) == 3 or key in VECTORS]
ENUMS = dict(temp_mode=("visual_kelvin", "physical"), aperture_type=("none", "circular",
             "hexagonal", "newtonian_4vane"), tonemap_operator=("lupton_asinh", "aces_lum", "agx", "none", "filmic_chroma"),
             lens_target_type=("none", "star_cluster", "bright_star", "emission_nebula", "twin_quasar"),
             integrator_precision=("mixed", "fp32", "fp64"))

class Settings(c.Structure):
    _fields_ = [(key, c.c_double * VECTORS[key] if key in VECTORS else c.c_double) for key in DOUBLE_FIELDS]
    _fields_ += [(key, c.c_int) for key in (
        "auto_exposure", "lens_target_type", "exact_subrays", "disk_orbit_sense", "temp_mode", "fbm_octaves", "hotspot_enable", "width", "height",
        "spp_min", "spp_max", "aperture_type", "tonemap_operator", "integrator_precision"
    )]

class Report(c.Structure):
    _fields_ = [("seconds", c.c_double), ("peak_mib", c.c_double),
                ("samples", c.c_ulonglong), ("unresolved", c.c_ulonglong), ("critical_pixels", c.c_ulonglong), ("geodesics", c.c_ulonglong), ("retried", c.c_ulonglong)]

class DisplayReport(c.Structure):
    _fields_ = [("percentile", c.c_double), ("gain", c.c_double), ("white_fraction", c.c_double)]

def number(value):
    return type(value) in (int, float) and math.isfinite(value)

def read_config(path):
    with path.open("rb") as stream: return tomllib.load(stream) if path.suffix == ".toml" else json.load(stream)

def cli_overrides(args):
    overrides = {}
    for entry in args.set:
        key, equal, value = entry.partition("=")
        if not equal: raise ValueError("--set expects KEY=JSON")
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    return overrides

def geometry(config):
    a = config["spin"] * config["disk_orbit_sense"]
    z1 = 1 + (1-a*a)**(1/3)*((1+a)**(1/3)+(1-a)**(1/3))
    z2 = math.sqrt(3*a*a+z1*z1)
    isco = 3+z2-math.copysign(math.sqrt(max(0, (3-z1)*(3+z1+2*z2))), a)
    return 1 + math.sqrt(1 - a*a), isco

def load_settings(overrides):
    config = DEFAULTS.copy()
    unknown = overrides.keys() - config.keys()
    if unknown: raise ValueError("unknown settings " + ", ".join(sorted(unknown)))
    config.update(overrides)
    for key, low, high in SCALARS:
        value = config[key]
        if not number(value) or not low <= value <= high:
            raise ValueError(f"{key} must be within [{low}, {high}]")
    if config["tonemap_operator"] == "aces": config["tonemap_operator"] = "aces_lum"
    for key, length in VECTORS.items():
        value = config[key]
        if not isinstance(value, list) or len(value) != length or not all(map(number, value)):
            raise ValueError(f"{key} requires {length} finite numbers")
    for key, choices in ENUMS.items():
        if config[key] not in choices: raise ValueError(f"{key} must be one of {choices}")
    for key, (low, high) in PAIR_LIMITS.items():
        values = config[key]
        lengths = (1, 2) if key == "gpu_devices" else (2,)
        if (not isinstance(values, list) or len(values) not in lengths
                or any(type(v) is not int or not low <= v <= high for v in values)):
            raise ValueError(f"invalid {key}")
    for key, low, high in (("disk_orbit_sense", -1, 1), ("fbm_octaves", 1, 10)):
        if type(config[key]) is not int or not low <= config[key] <= high: raise ValueError(f"invalid {key}")
    rh, stable = geometry(config)
    rin, rout = config["r_in_rg"], config["r_out_rg"]
    if (config["disk_orbit_sense"] == 0 or type(config["hotspot_enable"]) is not bool
            or any(type(config[key]) is not bool for key in ("auto_exposure", "exact_subrays"))
            or any(abs(x) > 10 for x in config["lens_target_offset_deg"])
            or any(abs(x) > .5 for x in config["camera_pan_xy"])
            or 0 < config["core_h_over_r"] < .0005
            or not isinstance(config["starmap_hdr_path"], str)
            or config["hotspot_coords_rg_deg"][2] <= 0 or math.hypot(*config["observer_beta_vec"]) >= .99
            or config["camera_r_rg"] < 1.5 * rh or (rin != 0 and rin < rh)
            or rout <= max(rin, stable) or config["spp_min_max"][0] > config["spp_min_max"][1]
            or len(set(config["gpu_devices"])) != len(config["gpu_devices"])):
        raise ValueError("invalid camera, disk geometry, sample order, device list, or sky path")
    sizes = dict(zip(("width", "height", "spp_min", "spp_max"), (*config["resolution"], *config["spp_min_max"])))
    native = config | sizes | {key: options.index(config[key]) for key, options in ENUMS.items()}
    return Settings(*(kind(*native[key]) if key in VECTORS else native[key]
                      for key, kind in Settings._fields_)), config

def load_library():
    lib = c.CDLL(str(ROOT / "build/libkerr.so"))
    p = c.POINTER
    lib.kerr_settings_size.restype = c.c_size_t
    if lib.kerr_settings_size() != c.sizeof(Settings):
        raise RuntimeError("renderer settings ABI mismatch, rebuild with ./build.sh")
    lib.sky_read.argtypes, lib.sky_read.restype = [c.c_char_p, p(c.c_int), p(c.c_int)], c.c_void_p
    lib.sky_free.argtypes, lib.sky_free.restype = [c.c_void_p], None
    lib.kerr_render.argtypes = [p(Settings), p(c.c_int), c.c_int, c.c_void_p, c.c_int, c.c_int,
                                p(c.c_float), p(Report), c.c_int]
    lib.kerr_physics.argtypes = [p(Settings), c.c_int]
    lib.kerr_benchmark.argtypes = [p(Settings), p(c.c_int)]
    lib.kerr_optics.argtypes = [p(Settings), c.c_int, p(c.c_float), p(c.c_double)]
    lib.save_exr.argtypes = [c.c_char_p, p(c.c_float), c.c_int, c.c_int]
    lib.save_display.argtypes = [
        c.c_char_p, c.c_char_p, p(c.c_float), c.c_int, c.c_int, c.c_int, c.c_double, c.c_int,
        *[c.c_double] * 7, p(DisplayReport),
    ]
    return lib

def get_sky(lib, cache, config):
    if not config["starmap_hdr_path"] or not config["star_exposure_scale"]: return None, 0, 0
    path = (ROOT / config["starmap_hdr_path"]).resolve()
    if path not in cache:
        width, height = c.c_int(), c.c_int()
        sky = lib.sky_read(os.fsencode(path), c.byref(width), c.byref(height))
        if not sky: raise RuntimeError(f"failed to load {path}")
        cache[path] = sky, width.value, height.value
        print(f"Sky loaded: {path.name}, {width.value}×{height.value}", flush=True)
    return cache[path]

def sync_file(path):
    with path.open("rb") as stream: os.fsync(stream.fileno())

def render(lib, cache, settings, config, output):
    started = time.perf_counter()
    width, height = config["resolution"]
    devices = (c.c_int * len(config["gpu_devices"]))(*config["gpu_devices"])
    rgb = (c.c_float * (width * height * 3))()
    sky, sw, sh = get_sky(lib, cache, config)
    report = Report()
    rc = lib.kerr_render(c.byref(settings), devices, len(devices), sky, sw, sh, rgb, c.byref(report), 1)
    if rc: raise RuntimeError("CUDA rendering failed")
    print(f"Tracing: {report.seconds:.2f}s, {report.samples:,} rays, "
          f"{report.samples/(width*height):.2f} spp, critical pixels {report.critical_pixels:,}, "
          f"independent geodesics {report.geodesics:,}, FP64 retries {report.retried:,}, "
          f"unresolved {report.unresolved:,}", flush=True)
    if report.unresolved: raise RuntimeError("unresolved geodesics")
    optics_peak = c.c_double()
    optics_started = time.perf_counter()
    if lib.kerr_optics(c.byref(settings), devices[0], rgb, c.byref(optics_peak)):
        raise RuntimeError("diffraction convolution failed")
    optics_seconds = time.perf_counter() - optics_started
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {extension: output.parent / f"{output.name}.{extension}"
             for extension in ("exr", "png", "jpg")}
    pending = {key: path.with_suffix(path.suffix + ".part") for key, path in files.items()}
    if lib.save_exr(os.fsencode(pending["exr"]), rgb, width, height): raise RuntimeError("EXR export failed")
    display = DisplayReport()
    if lib.save_display(os.fsencode(pending["png"]), os.fsencode(pending["jpg"]), rgb, width, height,
                        settings.tonemap_operator, settings.exposure_ev, settings.auto_exposure,
                        settings.auto_exposure_percentile, settings.asinh_softness,
                        settings.asinh_white_point, settings.highlight_core_whiten, settings.toe_power,
                        settings.chroma_gamma, settings.highlight_whiten, c.byref(display)):
        raise RuntimeError("PNG or JPG export failed")
    for key, path in pending.items():
        sync_file(path)
        path.replace(files[key])
    rh, isco = geometry(config)
    record = dict(
        id=output.name, parameters=config, files={key: path.name for key, path in files.items()},
        horizon_rg=rh, isco_rg=isco, einstein_angle_deg=math.degrees(math.sqrt(4/settings.camera_r_rg)),
        seconds=round(time.perf_counter()-started, 3), trace_seconds=round(report.seconds, 3),
        optics_seconds=round(optics_seconds, 3), samples=report.samples,
        mean_spp=report.samples/(width*height), unresolved=report.unresolved,
        critical_pixels=report.critical_pixels, geodesics=report.geodesics,
        fp64_pixel_retries=report.retried, trace_peak_mib=report.peak_mib,
        optics_peak_mib=optics_peak.value, peak_mib=max(report.peak_mib, optics_peak.value),
        exposure_value_percentile=display.percentile, exposure_gain=display.gain,
        white_fraction=display.white_fraction, file_bytes={key: path.stat().st_size for key, path in files.items()},
    )
    print("FRAME " + json.dumps({k: v for k, v in record.items() if k != "parameters"}, ensure_ascii=False),
          flush=True)
    return record

def write_json(path, data, *, ensure_ascii=True):
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(data, ensure_ascii=ensure_ascii, indent=2) + "\n")
    sync_file(pending)
    pending.replace(path)

def write_manifest(path, records):
    write_json(path, {"shots": list(records.values())}, ensure_ascii=False)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

REFERENCES = {"01_fiery_reference_flagship": "v3", "01_reference_closeup_maelstrom": "v4"}

def committed(record, config, root):
    return (record and record["parameters"] == config
            and all((root / record["files"][ext]).is_file()
                    and (root / record["files"][ext]).stat().st_size == record["file_bytes"][ext]
                    for ext in ("png", "jpg", "exr")))

def inspect_reference(root, config, record):
    version = REFERENCES[record["id"]]
    if version == "v4":
        from audit_v4 import audit
    else:
        from audit_v3 import audit
    width, height = config["resolution"]
    report = audit(root / record["files"]["png"], width, height)
    path = root / "01_reference_audit.json"
    write_json(path, report)
    print("REFERENCE AUDIT " + json.dumps(report["checks"]), flush=True)
    if not report["all_pass"]: raise RuntimeError(f"{version} reference gate failed. See {path}")

def run_batch(lib, cache, args, overrides):
    suite = read_config(args.batch)
    shared = suite.get("defaults", {})
    shots = {}
    for shot in suite["shots"]:
        shot_id = shot["id"]
        if not isinstance(shot_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", shot_id) or shot_id in shots:
            raise ValueError(f"invalid or repeated shot id {shot_id}")
        shot_values = {key: value for key, value in shot.items() if key != "id"}
        shots[shot_id] = load_settings(shared | shot_values | overrides)
    if args.only and args.only not in shots: raise ValueError(f"unknown shot {args.only}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.json"
    records = {}
    if manifest.exists():
        records = {record["id"]: record for record in json.loads(manifest.read_text())["shots"]}
    reference_id = next(iter(shots), None)
    reference_gate = reference_id in REFERENCES
    if reference_gate and args.only and args.only != reference_id:
        _, reference_config = shots[reference_id]
        reference = records.get(reference_id)
        if reference_config["resolution"] != [7680, 4320] or not committed(
                reference, reference_config, args.output_dir):
            raise RuntimeError("render and pass the native reference before other shots")
        inspect_reference(args.output_dir, reference_config, reference)
    for index, (shot_id, (settings, config)) in enumerate(shots.items(), 1):
        if args.only and shot_id != args.only: continue
        previous = records.get(shot_id)
        if args.resume and committed(previous, config, args.output_dir):
            print(f"[{index}/{len(shots)}] complete: {shot_id}", flush=True)
        else:
            print(f"[{index}/{len(shots)}] rendering: {shot_id}", flush=True)
            records[shot_id] = render(lib, cache, settings, config, args.output_dir / shot_id)
            records = {key: records[key] for key in shots if key in records}
            write_manifest(manifest, records)
        if reference_gate and shot_id == reference_id:
            if config["resolution"] == [7680, 4320]:
                inspect_reference(args.output_dir, config, records[shot_id])
            elif not args.only: raise RuntimeError("only the native 8K reference can release the sequence")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="flat TOML or JSON settings")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    parser.add_argument("--output", type=Path, default=ROOT / "output/kerr_v4_8k", help="output stem")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/suite_16_v4")
    parser.add_argument("--only", metavar="ID", help="select one batch shot")
    parser.add_argument("--resume", action="store_true", help="skip committed, matching batch shots")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--batch", type=Path, metavar="SUITE_TOML")
    mode.add_argument("--self-test", action="store_true", help="physics checks and timed 4K comparison")
    mode.add_argument("--physics-test", action="store_true", help="physics checks only")
    args = parser.parse_args()
    cache, status = {}, 0
    try:
        if not args.batch and (args.resume or args.only):
            raise ValueError("--resume and --only require --batch")
        if args.batch and args.config: raise ValueError("--batch already supplies its configuration")
        lib = load_library()
        overrides = cli_overrides(args)
        if args.batch:
            run_batch(lib, cache, args, overrides)
        else:
            base = read_config(args.config) if args.config else {}
            settings, config = load_settings(base | overrides)
            devices = (c.c_int * len(config["gpu_devices"]))(*config["gpu_devices"])
            if args.self_test or args.physics_test:
                if args.self_test and len(devices) != 2:
                    raise ValueError("--self-test requires two configured GPUs")
                status = lib.kerr_physics(c.byref(settings), devices[0])
                if args.self_test: status |= lib.kerr_benchmark(c.byref(settings), devices)
            else: render(lib, cache, settings, config, args.output)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        status = 1
    finally:
        for sky, _, _ in cache.values(): lib.sky_free(sky)
    return int(status != 0)

if __name__ == "__main__": sys.exit(main())
