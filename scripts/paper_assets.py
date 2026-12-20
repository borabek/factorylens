"""Tables and figures for the paper, written from the result files.

Like docs/results.md, no number in paper/ is typed by hand: every table in
paper/generated/ comes from results/ through this script, and the figures are
copied from docs/figures/. Run it before compiling the paper.

usage: uv run python scripts/paper_assets.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from factorylens import conformal, corruptions, experiments

OUT = Path("paper/generated")
FIGURES = Path("paper/figures")
ANALYSIS = Path("results/analysis")
FIGURE_FILES = [
    "drift_stream.png",
    "robustness.png",
    "fault_stream.png",
    "data_efficiency.png",
    "corruptions.png",
    "demo_stream.png",
    "conformal.png",
    "rgb_vs_3d_defect_types.png",
]
NAMES = {
    "rgb": "RGB",
    "fpfh": "3D",
    "early": "Early fusion",
    "late": "Late fusion",
    "reliable_window": "Reliability fusion",
    "reliable_extent": "\\quad + extent signal",
}


def f3(x: float) -> str:
    return f"{x:.3f}"


def per_category(results_dir: str, metric: str = "image_auroc") -> pd.Series:
    runs = experiments.collect(results_dir)
    if "k" in runs:
        runs = runs[runs["k"].isna()]
    return runs.groupby("category")[metric].mean()


def write(name: str, lines: list[str]) -> None:
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def btf_table() -> None:
    ref = json.loads(Path("configs/reference/btf.json").read_text())
    paper = {m: np.mean(v["image_auroc"]) for m, v in ref["methods"].items()}
    rows = [
        ("RGB", per_category("results/rgb-btf-btfprep").mean(), paper["RGB iNet"]),
        ("FPFH", per_category("results/fpfh-btfprep").mean(), paper["FPFH"]),
        (
            "RGB + FPFH, concatenated",
            per_category("results/btf-btfprep").mean(),
            paper["BTF (RGB + FPFH)"],
        ),
        ("RGB + FPFH, halves balanced", per_category("results/btf-balanced-btfprep").mean(), None),
    ]
    write(
        "btf",
        [
            "\\begin{tabular}{lcc}",
            "\\toprule",
            "Back to the Feature setup & ours & published \\\\",
            "\\midrule",
            *[f"{n} & {f3(o)} & {f3(p) if p is not None else '--'} \\\\" for n, o, p in rows],
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def sweep_tables() -> None:
    k = pd.read_csv(ANALYSIS / "sweep_kshot.csv")
    k["k"] = k["k"].map(lambda v: "all" if v == float("inf") else str(int(v)))
    models = ["rgb", "fpfh", "early", "late"]
    cols = ["1", "5", "10", "50", "all"]
    lines = [
        "\\begin{tabular}{l" + "c" * len(cols) + "}",
        "\\toprule",
        "Training images & " + " & ".join(cols) + " \\\\",
        "\\midrule",
    ]
    for m in models:
        part = k[k["model"] == m].set_index("k")
        cells = []
        for c in cols:
            r = part.loc[c]
            sd = (
                ""
                if pd.isna(r["image_auroc_sd"])
                else f"\\,{{\\scriptsize$\\pm${r['image_auroc_sd']:.3f}}}"
            )
            cells.append(f"{r['image_auroc']:.3f}{sd}")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
    write("kshot", [*lines, "\\bottomrule", "\\end{tabular}"])


def robustness_tables() -> None:
    summ = pd.read_csv(ANALYSIS / "robustness_summary.csv")
    clean = summ.drop_duplicates("model").set_index("model")["clean"]
    by = summ.groupby(["sensor", "model"])["mean"].mean()
    aupro = summ.groupby(["sensor", "model"])["aupro_mean"].mean()
    rob = pd.read_csv(ANALYSIS / "robustness.csv")
    clean_aupro = rob[rob["corruption"] == "clean"].set_index("detector")["aupro"]
    models = ["rgb", "fpfh", "early", "late", "reliable_window", "reliable_extent"]
    lines = [
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{image AUROC} & \\multicolumn{3}{c}{AUPRO} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        " & clean & RGB corr. & 3D corr. & clean & RGB corr. & 3D corr. \\\\",
        "\\midrule",
    ]
    for m in models:
        lines.append(
            f"{NAMES[m]} & {f3(clean[m])} & {f3(by[('rgb', m)])} & {f3(by[('xyz', m)])} & "
            f"{f3(clean_aupro[m])} & {f3(aupro[('rgb', m)])} & {f3(aupro[('xyz', m)])} \\\\"
        )
    lines += [
        "\\midrule",
        f"Healthy sensor alone & -- & {f3(clean['fpfh'])} & {f3(clean['rgb'])} & -- & "
        f"{f3(clean_aupro['fpfh'])} & {f3(clean_aupro['rgb'])} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    write("robustness", lines)

    table = summ.pivot(index="corruption", columns="model", values="mean")
    sensor = summ.drop_duplicates("corruption").set_index("corruption")["sensor"]
    order = [c for c in corruptions.CORRUPTIONS if c in table.index]
    lines = [
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Corruption & sensor & healthy & early & late & reliability & + extent \\\\",
        "\\midrule",
    ]
    for c in order:
        healthy = clean["fpfh"] if sensor[c] == "rgb" else clean["rgb"]
        name = c.replace("_", " ")
        lines.append(
            f"{name} & {'RGB' if sensor[c] == 'rgb' else '3D'} & {f3(healthy)} & "
            f"{f3(table.loc[c, 'early'])} & {f3(table.loc[c, 'late'])} & "
            f"{f3(table.loc[c, 'reliable_window'])} & {f3(table.loc[c, 'reliable_extent'])} \\\\"
        )
    write("corruptions", [*lines, "\\bottomrule", "\\end{tabular}"])


def alarm_table() -> None:
    cc = pd.read_csv(ANALYSIS / "conformal_clean.csv")
    cc = cc[cc["alpha"] == 0.1].groupby("detector")[["false_alarm", "detection"]].mean()
    cb = pd.read_csv(ANALYSIS / "conformal_broken.csv")
    cb = cb.groupby(["sensor", "detector"])[["false_alarm", "detection"]].mean()

    def cell(v: pd.Series) -> str:
        return f"{100 * v['false_alarm']:.0f}\\% / {100 * v['detection']:.0f}\\%"

    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        " & clean & RGB corrupted & 3D corrupted \\\\",
        "\\midrule",
    ]
    for m in ("late", "reliable_window", "reliable_extent"):
        clean = cell(cc.loc[m]) if m in cc.index else "--"
        lines.append(
            f"{NAMES[m]} & {clean} & {cell(cb.loc[('rgb', m)])} & {cell(cb.loc[('xyz', m)])} \\\\"
        )
    lines.append(
        f"Healthy sensor alone & -- & {cell(cb.loc[('rgb', 'healthy sensor')])} & "
        f"{cell(cb.loc[('xyz', 'healthy sensor')])} \\\\"
    )
    write("alarms", [*lines, "\\bottomrule", "\\end{tabular}"])


def numbers() -> None:
    """A few single values used in the text, as LaTeX macros."""
    stream = pd.read_csv(ANALYSIS / "fault_stream.csv")
    g = stream[
        stream["corruption"].isin(
            ["gaussian_noise", "defocus_blur", "jpeg", "depth_noise", "quantise"]
        )
    ]
    g = g.groupby("fusion").agg(
        after=("auroc_after", "mean"), delay=("delay", "median"), false=("false_switch", "mean")
    )
    conf = pd.read_csv(ANALYSIS / "acquisition_confound.csv").set_index("category")
    sens = pd.read_csv(ANALYSIS / "reliability_sensitivity.csv")
    rgb = (
        sens[(sens["sensor"] == "rgb") & (sens["window"] >= 8)]
        .groupby(["ramp", "window"])["auroc"]
        .mean()
    )
    cable = conf.loc["cable_gland", "background_mean"]
    values = {
        "delaySixteen": f"{g.loc['window 16', 'delay']:.0f}",
        "delayFour": f"{g.loc['window 4', 'delay']:.0f}",
        "afterSixteen": f3(g.loc["window 16", "after"]),
        "afterFour": f3(g.loc["window 4", "after"]),
        "afterLate": f3(g.loc["late", "after"]),
        "falseFour": f"{g.loc['window 4', 'false']:.1f}",
        "cableBackground": f"{max(cable, 1 - cable):.2f}",
        "sensMin": f3(rgb.min()),
        "sensMax": f3(rgb.max()),
    }
    values |= text_numbers() | latency_numbers() | sequential_numbers() | recalibration_numbers()
    values |= (
        recovery_numbers()
        | backbone_numbers()
        | followup_numbers()
        | drift_numbers()
        | harm_numbers()
        | theory_numbers()
    )
    write("numbers", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()])


def latency_numbers() -> dict[str, str]:
    """CPU cost of one part, from scripts/benchmark_latency.py."""
    stages = pd.read_csv(ANALYSIS / "latency_stages.csv")
    cpu = stages[(stages["device"] == "cpu") & (stages["banks"] == "float16")]
    cpu = cpu.set_index("threads")
    mps = stages[stages["device"] == "mps"]
    core = (
        pd.read_csv(ANALYSIS / "latency_coreset.csv")
        .groupby("coreset_ratio")
        .mean(numeric_only=True)
    )
    onnx = pd.read_csv(ANALYSIS / "latency_onnx.csv").set_index("threads")
    four = cpu.loc[4]
    return {
        "cpuMs": f"{four['total_ms']:.0f}",
        "cpuMsOne": f"{cpu.loc[1, 'total_ms']:.0f}",
        "fpfhShare": f"{100 * four['fpfh_ms'] / four['total_ms']:.0f}\\%",
        "mpsMs": f"{mps['total_ms'].iloc[0]:.0f}" if len(mps) else "--",
        "peakGb": f"{four['peak_mb'] / 1000:.1f}",
        "searchTen": f"{core.loc[0.1, 'banks_ms']:.0f}",
        "searchOne": f"{core.loc[0.01, 'banks_ms']:.0f}",
        "bankTen": f"{core.loc[0.1, 'bank_mb']:.0f}",
        "bankOne": f"{core.loc[0.01, 'bank_mb']:.0f}",
        "aurocTen": f3(core.loc[0.1, "auroc"]),
        "aurocOne": f3(core.loc[0.01, "auroc"]),
        "onnxOne": f"{onnx.loc[1, 'torch_ms']:.0f}",
        "onnxOneOrt": f"{onnx.loc[1, 'onnxruntime_ms']:.0f}",
    }


def recalibration_numbers() -> dict[str, str]:
    """Five confirmed-good parts with the camera corrupted, against the bar set in advance."""
    t = pd.read_csv(ANALYSIS / "recalibration.csv")
    w = t[(t["sensor"] == "rgb") & (t["detector"] == "window")]
    none, five = w[w["k"] == 0], w[(w["k"] == 5) & (w["rule"] == "any")]
    p = pd.read_csv(ANALYSIS / "recalibration_tests.csv").set_index(["metric", "versus"])["p"]
    occlusion = five[five["corruption"] == "occlusion"]["false_alarm"].mean()

    def pct(x: float) -> str:
        return f"{100 * x:.1f}\\%"

    return {
        "recalFalse": pct(five["false_alarm"].mean()),
        "recalCaught": pct(five["caught"].mean()),
        "recalNoneFalse": pct(none["false_alarm"].mean()),
        "recalNoneCaught": pct(none["caught"].mean()),
        "recalFalseP": f"{p['false_alarm', 'no confirmed parts']:.3f}",
        "recalCaughtP": f"{p['caught', 'no confirmed parts']:.3f}",
        "recalOcclusion": f"{100 * occlusion:.0f}\\%",
    }


def sequential_numbers() -> dict[str, str]:
    """The sequential test against the window, on conditions the prototype didn't see."""
    summary = pd.read_csv(ANALYSIS / "sequential_summary.csv")
    t = summary[~summary["seen"]].set_index("detector")
    s, w, four = t.loc["sequential e=0.1 A=1000"], t.loc["window 16"], t.loc["window 4"]
    p = pd.read_csv(ANALYSIS / "sequential_tests.csv").set_index(["versus", "metric"])["unseen_p"]
    bound = pd.read_csv(ANALYSIS / "sequential_bound.csv")
    corr = pd.read_csv(ANALYSIS / "sequential_corruptions.csv")
    corr = corr[corr["detector"] == "sequential e=0.1 A=1000"].set_index("corruption")

    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    def pct1(x: float) -> str:
        return f"{100 * x:.1f}\\%"

    return {
        "seqAfter": f3(s["auroc_after"]),
        "seqWindowAfter": f3(w["auroc_after"]),
        "seqFourAfter": f3(four["auroc_after"]),
        "seqDelay": f"{s['delay']:.0f}",
        "seqWindowDelay": f"{w['delay']:.0f}",
        "seqAlarm": pct(s["false_alarm_after"]),
        "seqWindowAlarm": pct(w["false_alarm_after"]),
        "seqCaught": pct(s["caught_after"]),
        "seqWindowCaught": pct(w["caught_after"]),
        "seqFlag": pct(s["false_flag"]),
        "seqWindowFlag": pct(w["false_flag"]),
        "seqFourFlag": pct(four["false_flag"]),
        "seqHealthyOff": pct1(s["healthy_off_after"]),
        "seqAfterP": f"{p['window 16', 'auroc_after']:.3f}",
        "seqAlarmP": f"{p['window 16', 'false_alarm_after']:.3f}",
        "seqFlagP": f"{p['window 16', 'false_flag']:.2f}",
        "seqCaughtP": f"{p['window 16', 'caught_after']:.3f}",
        "seqFourP": f"{p['window 4', 'auroc_after']:.2f}",
        "seqBoundOk": str(int((bound["false_flag"] <= bound["bound"]).sum())),
        "seqBoundAll": str(len(bound)),
        "seqTilt": pct(corr.loc["tilt", "noticed"]),
        "seqMisregister": pct(corr.loc["misregister", "noticed"]),
    }


def recovery_numbers() -> dict[str, str]:
    """The recovery test (docs/prereg_recovery.md), on conditions the prototype didn't see."""
    summary = pd.read_csv(ANALYSIS / "recovery_summary.csv")
    t = summary[~summary["seen"]].set_index("detector")
    seen = summary[summary["seen"]].set_index("detector")
    crit = pd.read_csv(ANALYSIS / "recovery_criteria.csv")
    c = crit[crit["subset"] == "unseen"].set_index(
        crit[crit["subset"] == "unseen"]["criterion"].str[:2]
    )
    ca = crit[crit["subset"] == "all"].set_index(crit[crit["subset"] == "all"]["criterion"].str[:2])
    r, latch, w = t.loc["recovery"], t.loc["latching"], t.loc["window 16"]

    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    def pct1(x: float) -> str:
        return f"{100 * x:.1f}\\%"

    return {
        "recRepaired": f3(r["auroc_repaired"]),
        "recLatchRepaired": f3(latch["auroc_repaired"]),
        "recWindowRepaired": f3(w["auroc_repaired"]),
        "recGain": f"{c.loc['R1', 'value']:.3f}",
        "recGainP": f"{c.loc['R1', 'p']:.3f}",
        "recGainAll": f"{ca.loc['R1', 'value']:.3f}",
        "recDelay": f"{c.loc['R2', 'value']:.0f}",
        "recWindowDelay": f"{w['recovery_delay']:.0f}",
        "recFalse": pct1(c.loc["R3", "value"]),
        "recBound": pct1(c.loc["R3", "p"]),
        "recFault": f"{c.loc['R4', 'value']:+.4f}",
        "recFaultP": f"{c.loc['R4', 'p']:.2f}",
        "recRecovered": pct(r["recovered"]),
        "recSeenRecovered": pct(seen.loc["recovery", "recovered"]),
        "recWindowRecovered": pct(w["recovered"]),
        "recFlag": pct1(r["false_flag_before"]),
        "recWindowFlag": pct1(w["false_flag_before"]),
        "recFaultAuroc": f3(r["auroc_fault"]),
        "recWindowFaultAuroc": f3(w["auroc_fault"]),
        "recBrokenOff": pct(latch["broken_off_at_end"]),
        "recRecBrokenOff": pct1(r["broken_off_at_end"]),
    }


def followup_numbers() -> dict[str, str]:
    """Exploratory checks of the recovery test: settings, classical rules, DINO backbone."""

    def pct1(x: float) -> str:
        return f"{100 * x:.1f}\\%"

    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    sens = pd.read_csv(ANALYSIS / "recovery_sensitivity.csv").set_index("detector")
    pairs = sens[sens.index.str.startswith("pair")]
    main = pairs.loc["pair e=0.1 r=0.3 A=1000"]
    usable = pairs[~pairs.index.str.contains("r=0.1 ") & ~pairs.index.str.contains("A=100$")]
    hyst, cusum = sens.loc["hysteresis k=4"], sens.loc["cusum"]
    summary = pd.read_csv(ANALYSIS / "recovery_summary.csv")
    t = summary[~summary["seen"]].set_index("detector")

    def criteria(tag: str) -> pd.DataFrame:
        c = pd.read_csv(ANALYSIS / f"recovery_criteria{tag}.csv")
        c = c[c["subset"] == "unseen"]
        return c.set_index(c["criterion"].str[:2])

    dino, wrn = criteria("_dino"), criteria("_sev3")
    return {
        "fuRepairedMin": f3(usable["auroc_repaired"].min()),
        "fuRepairedMax": f3(usable["auroc_repaired"].max()),
        "fuLowRecRepaired": f3(pairs.loc["pair e=0.1 r=0.1 A=1000", "auroc_repaired"]),
        "fuLowRecRecovered": pct(pairs.loc["pair e=0.1 r=0.1 A=1000", "recovered"]),
        "fuSmallAFlag": pct(pairs.loc["pair e=0.1 r=0.3 A=100", "false_flag_before"]),
        "fuSmallAFalse": pct(pairs.loc["pair e=0.1 r=0.3 A=100", "false_recovery"]),
        "fuBoundsHeld": str(int((pairs["false_recovery"] <= pairs["bound"]).sum())),
        "fuSettings": str(len(pairs)),
        "fuMainRecovered": pct(main["recovered"]),
        "fuMainFlag": pct1(main["false_flag_before"]),
        "fuMainFalse": pct1(main["false_recovery"]),
        "fuMainAlarm": pct(main["false_alarm_fault"]),
        "fuHystRepaired": f3(hyst["auroc_repaired"]),
        "fuHystP": f"{hyst['repaired_vs_main_p']:.2f}",
        "fuHystFlag": pct1(hyst["false_flag_before"]),
        "fuHystFalse": pct1(hyst["false_recovery"]),
        "fuHystAlarm": pct(hyst["false_alarm_fault"]),
        "fuCusumFlag": pct(cusum["false_flag_before"]),
        "fuCusumRepaired": f3(cusum["auroc_repaired"]),
        "fuLateFault": f3(t.loc["late", "auroc_fault"]),
        "fuLateAlarm": pct(t.loc["late", "false_alarm_fault"]),
        "fuRecFaultAlarm": pct(t.loc["recovery", "false_alarm_fault"]),
        "fuDinoGain": f"{dino.loc['R1', 'value']:+.3f}",
        "fuDinoGainP": f"{dino.loc['R1', 'p']:.3f}",
        "fuDinoDelay": f"{dino.loc['R2', 'value']:.0f}",
        "fuDinoFalse": pct1(dino.loc["R3", "value"]),
        "fuDinoBound": pct1(dino.loc["R3", "p"]),
        "fuDinoFault": f"{dino.loc['R4', 'value']:+.4f}",
        "fuWrnSevGain": f"{wrn.loc['R1', 'value']:+.3f}",
    }


def theory_numbers() -> dict[str, str]:
    """What the health signal guarantees: rates against bounds (scripts/health_theory.py)."""
    wrn = (
        pd.read_csv(ANALYSIS / "health_theory_wideresnet.csv")
        .groupby("sensor")
        .mean(numeric_only=True)
    )
    cfm = pd.read_csv(ANALYSIS / "health_theory_cfm_clean.csv").mean(numeric_only=True)
    scale = (
        pd.read_csv(ANALYSIS / "health_theory_cfm_scale.csv")
        .groupby("map")
        .median(numeric_only=True)
    )

    def pct1(x: float) -> str:
        return f"{100 * x:.1f}\\%"

    return {
        "thPartRgb": pct1(wrn.loc["rgb", "part_rate"]),
        "thBoundRgb": pct1(wrn.loc["rgb", "part_bound"]),
        "thPartGeo": pct1(wrn.loc["3d", "part_rate"]),
        "thBoundGeo": pct1(wrn.loc["3d", "part_bound"]),
        "thWinRgb": pct1(wrn.loc["rgb", "window_rate"]),
        "thWinGeo": pct1(wrn.loc["3d", "window_rate"]),
        "thPartCfm": pct1(cfm["part_rate"]),
        "thBoundCfm": pct1(cfm["part_bound"]),
        "thCvTwo": f"{scale.loc['d2d', 'cv']:.2f}",
        "thCvThree": f"{scale.loc['d3d', 'cv']:.2f}",
        "thLiftTwo": f"{100 * scale.loc['d2d', 'lift_needed']:.0f}\\%",
        "thLiftThree": f"{100 * scale.loc['d3d', 'lift_needed']:.0f}\\%",
    }


def stream_table() -> None:
    """Switching rules on streams: abrupt fault then repair, and a fault that grows."""
    rec = pd.read_csv(ANALYSIS / "recovery_summary.csv")
    rec = rec[~rec["seen"]].set_index("detector")
    sens = pd.read_csv(ANALYSIS / "recovery_sensitivity.csv").set_index("detector")
    drift = pd.read_csv(ANALYSIS / "drift_summary.csv")
    drift = drift[drift["sensor"] == "all"].set_index("detector")

    def pct(x: float) -> str:
        return "--" if pd.isna(x) else f"{100 * x:.0f}\\%"

    def pct1(x: float) -> str:
        return "--" if pd.isna(x) else f"{100 * x:.1f}\\%"

    def num(x: float) -> str:
        return "--" if pd.isna(x) else f3(x)

    rows = {
        "Late fusion": (rec.loc["late"], None, drift.loc["late"]),
        "16-part window": (rec.loc["window 16"], None, drift.loc["window 16"]),
        "Hysteresis, 4 parts": (sens.loc["hysteresis k=4"], "h", drift.loc["hysteresis k=4"]),
        "Test pair (ours)": (sens.loc["pair e=0.1 r=0.3 A=1000"], "p", drift.loc["test pair"]),
    }
    lines = [
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        " & \\multicolumn{5}{c}{fault, then repair} & \\multicolumn{3}{c}{growing fault} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}",
        " & AUROC & false & AUROC & false & false & AUROC & false & false \\\\",
        " & fault & alarms & repaired & flags & recov. & & alarms & flags \\\\",
        "\\midrule",
    ]
    for label, (r, kind, d) in rows.items():
        false_rec = r["false_recovery"] if kind else float("nan")
        lines.append(
            f"{label} & {num(r['auroc_fault'])} & {pct(r['false_alarm_fault'])} & "
            f"{num(r['auroc_repaired'])} & {pct1(r['false_flag_before'])} & {pct1(false_rec)} & "
            f"{num(d['auroc_drift'])} & {pct(d['false_alarm_drift'])} & "
            f"{pct1(d['false_flag_before'])} \\\\"
        )
    write("streams", [*lines, "\\bottomrule", "\\end{tabular}"])


def drift_numbers() -> dict[str, str]:
    d = pd.read_csv(ANALYSIS / "drift_summary.csv")
    a = d[d["sensor"] == "all"].set_index("detector")
    t = pd.read_csv(ANALYSIS / "drift_tests.csv").set_index(["versus", "metric"])

    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    return {
        "drLate": f3(a.loc["late", "auroc_drift"]),
        "drPair": f3(a.loc["test pair", "auroc_drift"]),
        "drWindow": f3(a.loc["window 16", "auroc_drift"]),
        "drHyst": f3(a.loc["hysteresis k=4", "auroc_drift"]),
        "drLateP": f"{t.loc[('late', 'auroc_drift'), 'p']:.3f}",
        "drWindowP": f"{t.loc[('window 16', 'auroc_drift'), 'p']:.3f}",
        "drHystP": f"{t.loc[('hysteresis k=4', 'auroc_drift'), 'p']:.2f}",
        "drLateAlarm": pct(a.loc["late", "false_alarm_drift"]),
        "drPairAlarm": pct(a.loc["test pair", "false_alarm_drift"]),
        "drPairFlag": pct(a.loc["test pair", "false_flag_before"]),
        "drHystFlag": pct(a.loc["hysteresis k=4", "false_flag_before"]),
        "drWindowFlag": pct(a.loc["window 16", "false_flag_before"]),
        "drPairNoticed": pct(a.loc["test pair", "noticed"]),
        "drPairDelay": f"{a.loc['test pair', 'delay']:.0f}",
        "drWindowDelay": f"{a.loc['window 16', 'delay']:.0f}",
        "drRgbNoticed": pct(
            d.set_index(["sensor", "detector"]).loc[("rgb", "test pair"), "noticed"]
        ),
        "drXyzNoticed": pct(
            d.set_index(["sensor", "detector"]).loc[("xyz", "test pair"), "noticed"]
        ),
    }


def harm_numbers() -> dict[str, str]:
    """Do the faults the sequential test misses matter? Detection rate against damage."""
    from scipy import stats

    seq = pd.read_csv(ANALYSIS / "sequential_corruptions.csv")
    seq = seq[seq["detector"] == "sequential e=0.1 A=1000"].set_index("corruption")
    rob = pd.read_csv(ANALYSIS / "robustness_summary.csv")
    late = rob[rob["model"] == "late"].set_index("corruption")
    drop = late["mean"] - late["clean"]
    broken = pd.read_csv(ANALYSIS / "conformal_broken.csv")
    far = broken[broken["detector"] == "late"].groupby("corruption")["false_alarm"].mean()
    rho, p = stats.spearmanr(seq["noticed"], drop.loc[seq.index])

    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    return {
        "hideTiltNoticed": pct(seq.loc["tilt", "noticed"]),
        "hideMisNoticed": pct(seq.loc["misregister", "noticed"]),
        "hideTiltDrop": f"{drop['tilt']:+.3f}",
        "hideMisDrop": f"{drop['misregister']:+.3f}",
        "hideTiltAlarm": pct(far["tilt"]),
        "hideMisAlarm": pct(far["misregister"]),
        "hideRho": f"{rho:.2f}",
        "hideP": f"{p:.3f}",
    }


def backbone_numbers() -> dict[str, str]:
    """The robustness comparisons with a DINO ViT-S/8 in place of the WideResNet."""
    t = pd.read_csv(ANALYSIS / "backbone_check.csv").set_index("quantity")
    out = {}
    for col, tag in (("wide_resnet50_2", "Wrn"), ("dino_vits8", "Dino")):
        c = t[col]
        out |= {
            f"bb{tag}Rgb": f3(c["rgb none"]),
            f"bb{tag}Early": f3(c["early none"]),
            f"bb{tag}Late": f3(c["late rgb"]),
            f"bb{tag}Rel": f3(c["reliable_window rgb"]),
            f"bb{tag}Gain": f"{c['reliable_window-late rgb diff']:+.3f}",
            f"bb{tag}GainP": f"{c['reliable_window-late rgb p']:.3f}",
            f"bb{tag}Wins": f"{c['reliable_window-late rgb wins']:.0f}",
            f"bb{tag}Below": f"{c['early below healthy']:.0f}",
        }
    return out


def text_numbers() -> dict[str, str]:
    """The other values the text quotes, so none of them is typed by hand either."""
    ref = json.loads(Path("configs/reference/btf.json").read_text())
    runs = experiments.collect("results/btf-balanced-btfprep")
    weights = [
        json.loads((Path("results/btf-balanced-btfprep") / f).read_text())["config"][
            "fpfh_weight_fitted"
        ]
        for f in runs["file"]
    ]
    rob = pd.read_csv(ANALYSIS / "robustness_summary.csv")
    clean = rob.drop_duplicates("model").set_index("model")["clean"]
    occl = rob[rob["corruption"] == "occlusion"].set_index("model")["mean"]
    by = rob.groupby(["sensor", "model"])["mean"].mean()
    aupro = rob.groupby(["sensor", "model"])["aupro_mean"].mean()
    cc = pd.read_csv(ANALYSIS / "conformal_clean.csv")
    clean_far = cc[cc["alpha"] == 0.1].groupby("detector")["false_alarm"].mean()
    broken = pd.read_csv(ANALYSIS / "conformal_broken.csv")
    rgb = broken[broken["sensor"] == "rgb"]
    far = rgb.groupby("detector")["false_alarm"].mean()
    no_occl = rgb[rgb["corruption"] != "occlusion"].groupby("detector")["false_alarm"].mean()
    checks = pd.read_csv(ANALYSIS / "conformal_checks.csv")
    tire = checks[(checks["check"] == "exchangeability") & (checks["sensor"] == "fpfh")]
    tire = tire.set_index("category").loc["tire"]
    n_val = int(pd.read_csv(ANALYSIS / "conformal_clean.csv")["n"].median())
    lo, hi = conformal.false_alarm_quantiles(n_val, 0.1, [0.05, 0.95])
    kt = pd.read_csv(ANALYSIS / "sweep_kshot_tests.csv")
    fifty = kt[(kt["k"] == 50) & (kt["model"] == "early") & (kt["versus"] == "best single")]

    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    return {
        "btfConcat": f3(per_category("results/btf-btfprep").mean()),
        "btfPaper": f3(np.mean(ref["methods"]["BTF (RGB + FPFH)"]["image_auroc"])),
        "btfBalanced": f3(per_category("results/btf-balanced-btfprep").mean()),
        "spreadMin": f"{1 / max(weights):.0f}",
        "spreadMax": f"{1 / min(weights):.0f}",
        "earlyOurs": f3(clean["early"]),
        "lateRgb": f3(by[("rgb", "late")]),
        "reliableRgb": f3(by[("rgb", "reliable_window")]),
        "healthyRgb": f3(clean["fpfh"]),
        "lateAuproRgb": f3(aupro[("rgb", "late")]),
        "reliableAuproRgb": f3(aupro[("rgb", "reliable_window")]),
        "reliableAuproGeo": f3(aupro[("xyz", "reliable_window")]),
        "cleanFalse": pct(clean_far["reliable_window"]),
        "occlusionPerImage": f3(occl["reliable"]),
        "occlusionLate": f3(occl["late"]),
        "extentCost": f3(clean["reliable_window"] - clean["reliable_extent"]),
        "lateRgbFalse": pct(far["late"]),
        "reliableRgbFalse": pct(far["reliable_window"]),
        "extentRgbFalse": pct(far["reliable_extent"]),
        "healthyRgbFalse": pct(far["healthy sensor"]),
        "reliableRgbFalseNoOcclusion": pct(no_occl["reliable_window"]),
        "tireFalse": pct(tire["false_alarm"]),
        "tireFive": pct(tire["false_alarm_plus5"]),
        "minCalibration": str(conformal.min_calibration(0.05, 0.02)),
        "betaLow": pct(lo),
        "betaHigh": pct(hi),
        "earlyFiftyP": f"{fifty['wilcoxon_p'].iloc[0]:.2f}",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    btf_table()
    sweep_tables()
    robustness_tables()
    alarm_table()
    stream_table()
    numbers()
    for f in FIGURE_FILES:
        shutil.copy(Path("docs/figures") / f, FIGURES / f)
    n = len(list(OUT.glob("*.tex")))
    print(f"wrote {n} tables to {OUT}, {len(FIGURE_FILES)} figures to {FIGURES}")


if __name__ == "__main__":
    main()
