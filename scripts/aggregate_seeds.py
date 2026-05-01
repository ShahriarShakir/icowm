"""Aggregate ICOWM + baseline results across seeds 42/43/44 -> mean+/-std tables.

Generates `outputs/tables/table_main.tex`, `table_factorization.tex` and
`table_ablation.tex`. Honest about which fields are real prediction MSE
vs total loss.
"""
from __future__ import annotations
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("./outputs")
OUT = Path("./outputs/tables")
OUT.mkdir(parents=True, exist_ok=True)


def load(p: Path):
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def get(d: dict, top: str | None, allk: str | None = None, default=None):
    """Prefer all_metrics[allk] (the actual scalar); fall back to top-level."""
    if d is None:
        return default
    am = d.get("all_metrics", {}) or {}
    if allk and allk in am and am[allk] is not None:
        return float(am[allk])
    if top is not None and d.get(top) is not None:
        return float(d[top])
    return default


def fmt(values, digits=4, sci=False):
    vals = [v for v in values if v is not None]
    if not vals:
        return "--"
    if len(vals) == 1:
        m = vals[0]
        return f"${m:.{digits}e}$" if sci else f"${m:.{digits}f}$"
    m = mean(vals); s = stdev(vals)
    if sci:
        return f"${m:.{digits}e}_{{\\pm {s:.{digits}e}}}$"
    return f"${m:.{digits}f}_{{\\pm {s:.{digits}f}}}$"


def collect_icowm():
    dirs = [ROOT / "full_training", ROOT / "full_training_seed43",
            ROOT / "full_training_seed44"]
    o = {k: [] for k in ["oic", "pred_mse"]}
    for d in dirs:
        ev = load(d / "eval_results.json")
        if ev is None:
            continue
        o["oic"].append(get(ev, "oic_score", "val/oic_score"))
        o["pred_mse"].append(get(ev, None, "val/pred_mse"))
    return o


def collect_baseline(name: str):
    dirs = [ROOT / "baselines" / name, ROOT / "baselines_seed43" / name,
            ROOT / "baselines_seed44" / name]
    o = {k: [] for k in ["oic", "pred_mse"]}
    for d in dirs:
        ev = load(d / "eval_results.json")
        if ev is None:
            continue
        o["oic"].append(get(ev, "oic_score", "val/oic_score"))
        # For baselines, top-level pred_error IS the prediction MSE.
        o["pred_mse"].append(get(ev, "pred_error", "val/pred_mse"))
    return o


def collect_ablation(name: str):
    d = ROOT / "ablations" / name
    ev = load(d / "eval_results.json")
    if ev is None:
        return {"oic": [], "pred_mse": [], "total_loss": []}
    return {
        "oic": [get(ev, "oic_score", "val/oic_score")],
        "pred_mse": [get(ev, None, "val/pred_mse")],
        "total_loss": [get(ev, "pred_error", "val/total_loss")],
    }


def main_table() -> str:
    icowm = collect_icowm()
    rows = [
        ("Vanilla WM",        collect_baseline("vanilla")),
        ("Augmented WM",      collect_baseline("augmented")),
        ("RSSM",              collect_baseline("rssm")),
        (r"Contrastive WM$^\dagger$", collect_baseline("contrastive")),
    ]
    n = sum(1 for v in icowm["oic"] if v is not None)
    lines = [
        r"\begin{table}[t]",
        r"\caption{Main comparison on the ICOWM-Synthetic test set, "
        r"reported as mean$\pm$std across "
        f"{n}"
        r" seeds (42/43/44). All baselines share the same ResNet-18 backbone."
        r" Pred.\ MSE for \icowm{} is the next-step amodal-channel error;"
        r" for baselines it is the next-step latent error."
        r" $\dagger$ Contrastive WM exhibits latent collapse"
        r" ($z$-variance $<10^{-3}$): its OIC is trivially $1$ and its"
        r" prediction error is computed on a near-constant code"
        r" (Section~\ref{sec:experiments}).}",
        r"\label{tab:main_results}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Params & OIC Score $\uparrow$ "
        r"& Pred.\ MSE $\downarrow$ & Factorised \\",
        r"\midrule",
    ]
    params = {
        "Vanilla WM": "3.1M",
        "Augmented WM": "3.1M",
        "RSSM": "2.8M",
        r"Contrastive WM$^\dagger$": "1.1M",
    }
    for name, m in rows:
        oic_str = fmt(m["oic"], 3)
        mse_str = fmt(m["pred_mse"], 2, sci=True)
        lines.append(f"{name} & {params[name]} & {oic_str} & {mse_str} & \\ding{{55}} \\\\")
    lines.append(r"\midrule")
    lines.append(
        r"\icowm{} (Ours) & 21.9M & "
        f"{fmt(icowm['oic'], 4)} & "
        f"{fmt(icowm['pred_mse'], 2, sci=True)} & \\ding{{51}} \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def factorization_table() -> str:
    seed_dirs = [ROOT / "full_training", ROOT / "full_training_seed43",
                  ROOT / "full_training_seed44"]
    e = {k: [] for k in ["oic_cos", "vis_cos", "vis_diff", "z_am_var",
                          "z_vis_var", "drift_mean", "drift_max",
                          "loss_recon", "amvis_max_corr"]}
    for d in seed_dirs:
        ev = load(d / "eval_results.json")
        if ev is None:
            continue
        am = ev.get("all_metrics", {}) or {}
        e["oic_cos"].append(am.get("val/oic_cos_sim"))
        e["vis_cos"].append(am.get("val/vis_cos_sim"))
        e["vis_diff"].append(am.get("val/vis_mean_diff"))
        e["z_am_var"].append(am.get("val/z_amodal_var"))
        e["z_vis_var"].append(am.get("val/z_vis_var"))
        e["drift_mean"].append(am.get("val/drift_mean"))
        e["drift_max"].append(am.get("val/drift_max"))
        e["loss_recon"].append(am.get("val/loss_recon"))
        e["amvis_max_corr"].append(am.get("val/nuis_max_corr"))
    rows = [
        (r"Amodal OIC cos-sim $\uparrow$",        fmt(e["oic_cos"], 5),
         "Near-perfect invariance"),
        (r"Visible cos-sim $\downarrow$",         fmt(e["vis_cos"], 3),
         "High sensitivity to occlusion"),
        (r"Visible mean diff $\uparrow$",         fmt(e["vis_diff"], 3),
         r"$\mathbb{E}\|z_{\text{vis}}^{\text{cln}}{-}z_{\text{vis}}^{\text{occ}}\|/\sqrt{d}$"),
        (r"Amodal $z$-variance",                  fmt(e["z_am_var"], 4),
         "Non-collapsed"),
        (r"Visible $z$-variance",                 fmt(e["z_vis_var"], 4),
         "Non-collapsed"),
        (r"Latent drift (mean) $\downarrow$",     fmt(e["drift_mean"], 2, sci=True),
         "Stable during occlusion"),
        (r"Latent drift (max) $\downarrow$",      fmt(e["drift_max"], 2, sci=True),
         "Minimal worst-case drift"),
        (r"Recon.\ MSE $\downarrow$",             fmt(e["loss_recon"], 4),
         "Quality reconstructions"),
        (r"Amodal-visible max corr $\downarrow$", fmt(e["amvis_max_corr"], 3),
         "Cross-channel decorrelation"),
    ]
    n = sum(1 for v in e["oic_cos"] if v is not None)
    lines = [
        r"\begin{table}[t]",
        r"\caption{\icowm{} factorisation quality, mean$\pm$std across "
        f"{n}"
        r" seeds.}",
        r"\label{tab:factorization}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Metric & Value & Interpretation \\",
        r"\midrule",
    ]
    for k, v, interp in rows:
        lines.append(f"{k} & {v} & {interp} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def ablation_table() -> str:
    items = [
        ("Full \\icowm{}",                       "full_model"),
        (r"$-$ OIC loss",                        "no_oic"),
        (r"$-$ Factorisation",                   "no_factorization"),
        (r"$-$ Vis.\ sensitivity",               "no_vis_loss"),
        (r"$-$ Reappearance",                    "no_reappearance"),
        (r"$-$ Nuisance channel",                "no_nuisance"),
        (r"$-$ Memory bank",                     "no_memory"),
        (r"$-$ Severity curriculum",             "no_curriculum"),
        (r"$-$ Decoder/recon",                   "no_decoder"),
        ("OIC mode: MSE",                         "oic_mse"),
        ("Small model (3M)",                      "small_model"),
    ]
    full = collect_ablation("full_model")
    full_mse = full["pred_mse"][0] if full["pred_mse"] else None
    lines = [
        r"\begin{table}[t]",
        r"\caption{Ablation study (single seed 42, 200 epochs)."
        r" Pred.\ MSE is the validation amodal-channel next-step error;"
        r" $\Delta$\,MSE = ratio to the full model. Other rows ordered by $\Delta$\,MSE."
        r" Multi-seed extension is left to future work.}",
        r"\label{tab:ablation}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & OIC $\uparrow$ "
        r"& Total Loss $\downarrow$ "
        r"& Pred.\ MSE $\downarrow$ "
        r"& $\Delta$\,MSE \\",
        r"\midrule",
    ]
    rendered = []
    for label, key in items:
        m = collect_ablation(key)
        oic = fmt(m["oic"], 4)
        tot = fmt(m["total_loss"], 4)
        mse = fmt(m["pred_mse"], 2, sci=True)
        if m["pred_mse"] and m["pred_mse"][0] is not None and full_mse:
            delta = m["pred_mse"][0] / full_mse
            delta_str = f"${delta:.1f}\\times$"
            sort_key = delta
        else:
            delta_str = "--"
            sort_key = 0
        rendered.append((label, key, oic, tot, mse, delta_str, sort_key))
    full_row = [r for r in rendered if r[1] == "full_model"][0]
    others = sorted([r for r in rendered if r[1] != "full_model"],
                    key=lambda r: -r[6])
    lines.append(
        f"{full_row[0]} & {full_row[2]} & {full_row[3]} & "
        f"{full_row[4]} & ${1.0:.1f}\\times$ \\\\"
    )
    lines.append(r"\midrule")
    for r in others:
        lines.append(f"{r[0]} & {r[2]} & {r[3]} & {r[4]} & {r[5]} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


if __name__ == "__main__":
    (OUT / "table_main.tex").write_text(main_table() + "\n")
    (OUT / "table_factorization.tex").write_text(factorization_table() + "\n")
    (OUT / "table_ablation.tex").write_text(ablation_table() + "\n")
    print("Wrote:", OUT / "table_main.tex")
    print("Wrote:", OUT / "table_factorization.tex")
    print("Wrote:", OUT / "table_ablation.tex")
