#!/usr/bin/env python3
"""Verification checks for the variable-pressure grand-potential fission-gas study (test0vp).

Modes:
  static          : check stationary radius, Laplace-Young pressure, and species conservation
  overpressurized : check expansion, pressure drop, c_g/c_v drop, negative mu_v, and gas
                    conservation (optional --check-equil TOL for long relaxation runs)
  two_bubble      : check distinct pressures P_left > P_right matching R2 / R1 from VTU output
                    and species conservation
"""
import argparse
import base64
import csv
import glob
import math
import os
import sys
import xml.etree.ElementTree as ET
import zlib


def find_col(keys, prefix):
    key = next((k for k in keys if k.startswith(prefix)), None)
    if key is None:
        sys.exit(f"missing column starting with {prefix!r} (available: {list(keys)})")
    return key


def read_csv(path):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        sys.exit(f"{path}: empty file")
    return rows


def rel_drift(values):
    ref = values[0]
    if ref == 0.0:
        return max(abs(v) for v in values)
    return max(abs(v - ref) for v in values) / abs(ref)


def read_last_vtu_points_fields(folder, fields):
    """Read points (x, y) and requested scalar fields from the last cycle of a .pvd collection."""
    import numpy as np

    vtk_types = {
        "Float64": np.float64, "Float32": np.float32,
        "Int32": np.int32, "Int64": np.int64,
        "UInt8": np.uint8, "UInt32": np.uint32, "UInt64": np.uint64,
    }

    def decode_array(text, vtk_type, header_type=np.uint32, compressed=False):
        text = "".join(text.split())
        dtype = vtk_types[vtk_type]
        if not compressed:
            hsize = np.dtype(header_type).itemsize
            hlen = 4 * math.ceil(hsize / 3)
            head = base64.b64decode(text[:hlen])
            nbytes = int(np.frombuffer(head[:hsize], dtype=header_type)[0])
            data = base64.b64decode(text[hlen:])
            if len(data) < nbytes:
                raw = base64.b64decode(text)
                data = raw[hsize:hsize + nbytes]
            return np.frombuffer(data[:nbytes], dtype=dtype)
        # vtkZLibDataCompressor: header is base64([nblocks, blocksize, last_blocksize,
        # csize_0, ...]), followed by base64-encoded zlib stream(s).
        hsize = np.dtype(header_type).itemsize
        pad_end = text.find("=")
        if pad_end != -1:
            split = pad_end + (1 if text[pad_end:pad_end + 2] == "==" else 0) + 1
            head_raw = base64.b64decode(text[:split])
            payload_raw = base64.b64decode(text[split:])
        else:
            # No '=' padding between header and payload: header starts with nblocks.
            n_init = int(np.frombuffer(base64.b64decode(text[:4 * math.ceil(hsize / 3)])[:hsize],
                                       dtype=header_type)[0])
            hlen_bytes = (3 + n_init) * hsize
            hlen_chars = 4 * math.ceil(hlen_bytes / 3)
            head_raw = base64.b64decode(text[:hlen_chars])
            payload_raw = base64.b64decode(text[hlen_chars:])
        header = np.frombuffer(head_raw, dtype=header_type)
        nblocks = int(header[0])
        csizes = [int(header[3 + i]) for i in range(nblocks)]
        chunks = []
        offset = 0
        for csz in csizes:
            chunks.append(zlib.decompress(payload_raw[offset:offset + csz]))
            offset += csz
        return np.frombuffer(b"".join(chunks), dtype=dtype)

    pvds = glob.glob(os.path.join(folder, "*.pvd"))
    if not pvds:
        sys.exit(f"no .pvd file in {folder}")
    root = ET.parse(pvds[0]).getroot()
    base = os.path.dirname(pvds[0])
    datasets = sorted(
        (float(ds.get("timestep")), os.path.dirname(os.path.join(base, ds.get("file"))))
        for ds in root.iter("DataSet")
    )
    if not datasets:
        sys.exit(f"no datasets in {pvds[0]}")
    last_time, last_dir = datasets[-1]
    pts_all = []
    fld_all = {f: [] for f in fields}
    for path in sorted(glob.glob(os.path.join(last_dir, "proc*.vtu"))):
        proot = ET.parse(path).getroot()
        header_type = vtk_types.get(proot.get("header_type", "UInt32"), np.uint32)
        compressed = "ZLib" in (proot.get("compressor") or "")
        piece = proot.find(".//Piece")
        arrays = {}
        for da in piece.iter("DataArray"):
            name = da.get("Name") or ""
            if name in ("", *fields):
                arrays[name if name else "Points"] = decode_array(
                    da.text or "", da.get("type"), header_type, compressed
                )
        pts_all.append(arrays["Points"].reshape(-1, 3)[:, :2])
        for f in fields:
            fld_all[f].append(arrays[f])
    return (
        last_time,
        np.vstack(pts_all),
        {f: np.concatenate(v) for f, v in fld_all.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True,
                        choices=["static", "overpressurized", "two_bubble"])
    parser.add_argument("--csv", required=True, help="path to time_specialized.csv")
    parser.add_argument("--folder", default=None, help="VTU folder (required for two_bubble)")
    parser.add_argument("--sigma", type=float, default=2.0, help="surface energy sigma_mb")
    parser.add_argument("--r1", type=float, default=8.0, help="left bubble radius (two_bubble)")
    parser.add_argument("--r2", type=float, default=14.0, help="right bubble radius (two_bubble)")
    parser.add_argument("--lx", type=float, default=80.0, help="domain width (two_bubble)")
    parser.add_argument("--tol-r", type=float, default=0.05)
    parser.add_argument("--tol-p", type=float, default=0.05)
    parser.add_argument("--tol-inv", type=float, default=1.0e-11)
    parser.add_argument("--check-equil", type=float, default=None,
                        help="optional tolerance for |P_end / (sigma / R_end) - 1|")
    args = parser.parse_args()

    rows = read_csv(args.csv)
    keys = rows[0].keys()
    t = [float(r[find_col(keys, "Time")]) for r in rows]
    hb = [float(r[find_col(keys, "h_b_integral")]) for r in rows]
    hbp = [float(r[find_col(keys, "h_b_P_integral")]) for r in rows]
    hbcg = [float(r[find_col(keys, "h_b_cg_integral")]) for r in rows]
    hbcv = [float(r[find_col(keys, "h_b_cv_integral")]) for r in rows]
    rho_v = [float(r[find_col(keys, "rho_v_integral")]) for r in rows]
    rho_g = [float(r[find_col(keys, "rho_g_integral")]) for r in rows]
    muv_int = [float(r[find_col(keys, "mu_v_integral")]) for r in rows]

    R = [math.sqrt(max(v, 0.0) / math.pi) for v in hb]
    P_bar = [p / max(v, 1.0e-30) for p, v in zip(hbp, hb)]
    ratio = [g / max(v, 1.0e-30) for g, v in zip(hbcg, hbcv)]

    ok = True
    drift_g = rel_drift(rho_g)
    drift_v = rel_drift(rho_v)
    print(f"[{args.mode}] {len(rows)} rows, t=[{t[0]:.3g}, {t[-1]:.3g}]")
    print(f"  R: {R[0]:.4f} -> {R[-1]:.4f}, P_bar: {P_bar[0]:.5f} -> {P_bar[-1]:.5f}, "
          f"cg/cv: {ratio[0]:.5f} -> {ratio[-1]:.5f}")
    print(f"  drift(rho_v) = {drift_v:.2e}, drift(rho_g) = {drift_g:.2e}")

    if drift_g > args.tol_inv:
        print(f"FAIL: rho_g drift {drift_g:.2e} > {args.tol_inv:.0e}")
        ok = False

    if args.mode == "static":
        if drift_v > args.tol_inv:
            print(f"FAIL: rho_v drift {drift_v:.2e} > {args.tol_inv:.0e}")
            ok = False
        r_err = abs(R[-1] / R[0] - 1.0)
        p_ly = args.sigma / R[-1]
        p_err = abs(P_bar[-1] / p_ly - 1.0)
        print(f"  static: |R/R0 - 1|={r_err:.2e}, |P/(sigma/R) - 1|={p_err:.2e} (P_LY={p_ly:.5f})")
        if r_err > args.tol_r:
            print(f"FAIL: radius drift {r_err:.2e} > {args.tol_r}")
            ok = False
        if p_err > args.tol_p:
            print(f"FAIL: pressure error {p_err:.2e} > {args.tol_p}")
            ok = False

    elif args.mode == "overpressurized":
        min_muv = min(muv_int)
        print(f"  overpressurized: min(mu_v_integral) = {min_muv:.5e}")
        if not (R[-1] > R[0]):
            print(f"FAIL: bubble did not expand ({R[0]:.4f} -> {R[-1]:.4f})")
            ok = False
        if not (P_bar[-1] < P_bar[0]):
            print(f"FAIL: pressure did not drop ({P_bar[0]:.5f} -> {P_bar[-1]:.5f})")
            ok = False
        if not (ratio[-1] < ratio[0]):
            print(f"FAIL: cg/cv did not decrease ({ratio[0]:.5f} -> {ratio[-1]:.5f})")
            ok = False
        if not (min_muv < 0.0):
            print(f"FAIL: mu_v did not go negative (min={min_muv:.5e})")
            ok = False
        if args.check_equil is not None:
            p_ly = args.sigma / R[-1]
            p_err = abs(P_bar[-1] / p_ly - 1.0)
            print(f"  equil check: |P_end/(sigma/R_end) - 1| = {p_err:.2e} (tol={args.check_equil})")
            if p_err > args.check_equil:
                print(f"FAIL: equilibrium pressure error {p_err:.2e} > {args.check_equil}")
                ok = False

    elif args.mode == "two_bubble":
        if drift_v > args.tol_inv:
            print(f"FAIL: rho_v drift {drift_v:.2e} > {args.tol_inv:.0e}")
            ok = False
        if not args.folder:
            sys.exit("--folder is required for --mode two_bubble")
        last_time, pts, flds = read_last_vtu_points_fields(
            args.folder, ("h_b", "pressure", "cg_over_cv")
        )
        hb_f = flds["h_b"]
        p_f = flds["pressure"]
        mask_l = (pts[:, 0] < 0.5 * args.lx) & (hb_f > 0.5)
        mask_r = (pts[:, 0] > 0.5 * args.lx) & (hb_f > 0.5)
        if not mask_l.any() or not mask_r.any():
            sys.exit("FAIL: missing left or right bubble nodes with h_b > 0.5")
        p_l = float((p_f[mask_l] * hb_f[mask_l]).sum() / hb_f[mask_l].sum())
        p_r = float((p_f[mask_r] * hb_f[mask_r]).sum() / hb_f[mask_r].sum())
        meas_ratio = p_l / p_r
        exp_ratio = args.r2 / args.r1
        err_ratio = abs(meas_ratio / exp_ratio - 1.0)
        print(f"  two_bubble (t={last_time:.3g}): P_left={p_l:.5f}, P_right={p_r:.5f}, "
              f"P_L/P_R={meas_ratio:.4f} (expected R2/R1={exp_ratio:.4f}, rel err={err_ratio:.2e})")
        if not (p_l > p_r):
            print("FAIL: expected P_left > P_right")
            ok = False
        if err_ratio > args.tol_p:
            print(f"FAIL: pressure ratio error {err_ratio:.2e} > {args.tol_p}")
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
