"""Parse Nsight Compute (.ncu-rep / .csv) files into structured hardware summaries.

Usage:
  python3 interview/profiling/scripts/parse_ncu_csv.py \
      --ncu-dir interview/profiling/ncu_rep \
      --csv-dir interview/profiling/csv \
      --out interview/profiling/csv/parsed_ncu_summary.json
"""

import argparse
import csv
import io
import json
import pathlib
import subprocess


def _to_float(val: str) -> float | None:
    if val is None:
        return None
    s = val.strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "inf"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _short_kernel_name(raw: str) -> str:
    if "at::native" in raw or "vectorized_elementwise_kernel" in raw:
        for fn in ("AbsFunctor", "AUnaryFunctor", "BinaryFunctor"):
            if fn in raw:
                return f"aten_elem({fn})"
        if "and_kernel_cuda" in raw:
            return "aten_reduce_all(isfinite)"
        return raw.split("(")[0].strip()
    if "slot_sum_kernel" in raw:
        dtype = "bf16" if "__nv_bfloat16" in raw else "fp32"
        k = "8" if "8>" in raw or ", 8," in raw else "6"
        return f"slot_sum_kernel<{dtype},K={k}>"
    head = raw.split("(")[0].strip()
    if "::" in head:
        head = head.split("::")[-1]
    if "<" in head:
        head = head.split("<")[0]
    return head.split()[-1]


def parse_suite(ncu_bin: str, ncu_rep: pathlib.Path, csv_path: pathlib.Path) -> list[dict]:
    if not csv_path.exists():
        res = subprocess.run(
            [ncu_bin, "--import", str(ncu_rep), "--csv"],
            check=True,
            capture_output=True,
            text=True,
        )
        csv_path.write_text(res.stdout)

    kernels: dict[int, dict] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            kid = int(row["ID"])
            entry = kernels.setdefault(
                kid,
                {
                    "id": kid,
                    "kernel_raw": row["Kernel Name"],
                    "kernel": _short_kernel_name(row["Kernel Name"]),
                    "grid": row["Grid Size"],
                    "block": row["Block Size"],
                    "metrics": {},
                    "stalls": {},
                    "rules": [],
                },
            )
            sec = row.get("Section Name", "")
            name = row.get("Metric Name", "")
            unit = row.get("Metric Unit", "")
            val = _to_float(row.get("Metric Value", ""))
            m = entry["metrics"]

            if sec == "GPU Speed Of Light Throughput":
                if name == "Compute (SM) Throughput":
                    m["sm_pct"] = val
                elif name == "Memory Throughput":
                    m["mem_pct"] = val
                elif name == "DRAM Throughput":
                    m["dram_pct"] = val
                elif name == "L1/TEX Cache Throughput":
                    m["l1_thru_pct"] = val
                elif name == "L2 Cache Throughput":
                    m["l2_thru_pct"] = val
                elif name == "Duration" and val is not None:
                    if unit == "ms":
                        m["dur_us"] = val * 1000.0
                    elif unit == "ns":
                        m["dur_us"] = val / 1000.0
                    else:
                        m["dur_us"] = val
            elif sec == "Memory Workload Analysis":
                if name == "Memory Throughput" and val is not None:
                    m["dram_gbs"] = val * 1000.0 if unit == "Tbyte/s" else val
                elif name == "L1/TEX Hit Rate":
                    m["l1_hit_pct"] = val
                elif name == "L2 Hit Rate":
                    m["l2_hit_pct"] = val
                elif name == "Local Memory Spilling Requests":
                    m["lmem_spill_reqs"] = val
                elif name == "Local Memory Spilling Request Overhead":
                    m["lmem_spill_pct"] = val
            elif sec == "Scheduler Statistics":
                if name == "Executed IPC Active":
                    m["exec_ipc"] = val
                elif name == "No Eligible":
                    m["no_eligible_pct"] = val
                elif name == "Active Warps Per Scheduler":
                    m["active_warps_sched"] = val
                elif name == "Eligible Warps Per Scheduler":
                    m["eligible_warps_sched"] = val
            elif sec == "Warp State Statistics":
                if name == "Warp Cycles Per Issued Instruction":
                    m["cpi"] = val
            elif sec == "Launch Statistics":
                if name == "Registers Per Thread":
                    m["regs"] = val
                elif name == "Dynamic Shared Memory Per Block" and val is not None:
                    m["dyn_smem_kb"] = val / 1000.0 if unit == "byte/block" else val
                elif name == "Static Shared Memory Per Block" and val is not None:
                    m["stat_smem_kb"] = val / 1000.0 if unit == "byte/block" else val
                elif name == "Waves Per SM":
                    m["waves_per_sm"] = val
            elif sec == "Occupancy":
                if name == "Block Limit SM":
                    m["lim_sm"] = val
                elif name == "Block Limit Registers":
                    m["lim_regs"] = val
                elif name == "Block Limit Shared Mem":
                    m["lim_smem"] = val
                elif name == "Block Limit Warps":
                    m["lim_warps"] = val
                elif name == "Theoretical Occupancy":
                    m["theo_occ_pct"] = val
                elif name == "Achieved Occupancy":
                    m["ach_occ_pct"] = val

            rule_name = row.get("Rule Name", "")
            rule_desc = row.get("Rule Description", "")
            if rule_name and rule_desc:
                pair = [rule_name, rule_desc[:200]]
                if pair not in entry["rules"]:
                    entry["rules"].append(pair)

    # Extract exact warp stall breakdown from --page raw
    if ncu_rep.exists():
        raw_res = subprocess.run(
            [ncu_bin, "--import", str(ncu_rep), "--page", "raw", "--csv"],
            check=True,
            capture_output=True,
            text=True,
        )
        rows = list(csv.reader(io.StringIO(raw_res.stdout)))
        if len(rows) >= 3:
            headers = rows[0]
            stall_cols = [
                (i, h)
                for i, h in enumerate(headers)
                if "smsp__average_warps_issue_stalled_" in h and h.endswith("_per_issue_active")
            ]
            for r in rows[2:]:
                if not r or not r[0].isdigit():
                    continue
                kid = int(r[0])
                if kid not in kernels:
                    continue
                stalls = {}
                for i, h in stall_cols:
                    v = _to_float(r[i])
                    if v is not None and v > 0:
                        stalls[h] = round(v, 2)
                kernels[kid]["stalls"] = dict(
                    sorted(stalls.items(), key=lambda kv: kv[1], reverse=True)[:4]
                )

    for entry in kernels.values():
        m = entry["metrics"]
        lims = {
            k: m[f"lim_{k.lower()}"]
            for k in ("SM", "Regs", "Smem", "Warps")
            if f"lim_{k.lower()}" in m and m[f"lim_{k.lower()}"] is not None
        }
        if lims:
            mn = min(lims.values())
            m["occ_limiter"] = "/".join(k for k, v in lims.items() if v == mn)

    return [kernels[i] for i in sorted(kernels)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ncu-bin", default="/usr/local/cuda-13.1/bin/ncu")
    p.add_argument("--ncu-dir", type=pathlib.Path, required=True)
    p.add_argument("--csv-dir", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()

    summary = {}
    for rep in sorted(args.ncu_dir.glob("*.ncu-rep")):
        suite = rep.stem
        csv_path = args.csv_dir / f"{suite}.csv"
        summary[suite] = parse_suite(args.ncu_bin, rep, csv_path)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {len(summary)} suites to {args.out}")


if __name__ == "__main__":
    main()
