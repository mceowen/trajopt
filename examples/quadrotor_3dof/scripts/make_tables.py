"""Result tables of the AutoSCvx chapter."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the example root
EXAMPLES = {"Quadrotor": HERE, "Unicycle": os.path.join(HERE, "..", "unicycle")}
METHODS = ["Variant 1", "Variant 2a", "Variant 2b", "Variant 3a", "Variant 3b"]
METHODS_TERM = METHODS
SWEEP_STEPS = [0.5, 1, 2, 5, 10, 20, 50, 100]
GAMMAS = [0.1, 1, 5, 10, 100]
SETTINGS = {"std": dict(compare="compare", dispersed="dispersed", gamma="dispersed_gamma", eq=r"Eq.~\eqref{eq:ch1-setting-std}",
                        name="standard setting", guess="straight-line guess of Eq.~\\eqref{eq:ch1-guess-waypoint}", disp="straight-line guesses through dispersed waypoints"),
            "term": dict(compare="compare_term", dispersed="dispersed_term", gamma="dispersed_term_gamma", eq=r"Eq.~\eqref{eq:ch1-setting-term}",
                         name="terminal-buffered setting", guess="propagated guess of Eq.~\\eqref{eq:ch1-guess-propagated}", disp="guesses propagated from dispersed initial states")}
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "plots", "ch1_tables.tex")

def load(ex, sub, name):
    p = os.path.join(EXAMPLES[ex], "plots", sub, name)
    return json.load(open(p)) if os.path.exists(p) else None

def fmt(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"

def nominal_table(key):
    S = SETTINGS[key]; L = []
    L += [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{llccccccc}", r"\toprule",
          r"\textbf{Problem} & \textbf{Variant} & \textbf{Conv.} & \textbf{Iter.} & \textbf{JAX (s)} & \textbf{SCP (s)} & \textbf{ms/iter.} & \textbf{Objective} & \textbf{Max.\ viol.} \\", r"\midrule"]
    for i, ex in enumerate(EXAMPLES):
        s = load(ex, S["compare"], "summary.json")
        if s is None: continue
        if i: L.append(r"\midrule")
        for j, m in enumerate(METHODS_TERM if key == "term" else METHODS):
            r = s[m]; conv = r["converged"]
            scp = f"{r['scp_time_s']:.2f}" if conv and r.get("scp_time_s") is not None else "--"
            mpi = f"{r['ms_per_iter']:.0f}" if r.get("ms_per_iter") is not None else "--"
            jax = f"{r['jax_compile_s']:.2f}" if r.get("jax_compile_s") is not None else "--"
            viol = f"{r['max_violation']:.1e}" if r.get("max_violation") is not None else "--"
            L.append(f"{ex if j == 0 else ''} & {m} & {'yes' if conv else 'no'} & {r['iterations']} & {jax} & {scp} & {mpi} & "
                     f"{fmt(r['objective'] if conv else None)} & {viol} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{Nominal runs in the {S['name']}: convergence, SCP iterations, JAX compilation time, SCP time excluding compilation, time per iteration, objective, and maximum re-propagated constraint violation.}}",
          rf"\label{{tab:ch1-nominal-{key}}}", r"\end{table}", ""]
    return L

def dispersed_table(key):
    S = SETTINGS[key]; L = []
    L += [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{llccccc}", r"\toprule",
          r"\textbf{Problem} & \textbf{Variant} & \textbf{Converged} & \textbf{Iterations} & \textbf{SCP time (s)} & \textbf{Objective} & \textbf{Max.\ viol.} \\", r"\midrule"]
    for i, ex in enumerate(EXAMPLES):
        t = load(ex, S["dispersed"], "stats.json")
        if t is None: continue
        if i: L.append(r"\midrule")
        for j, m in enumerate(METHODS_TERM if key == "term" else METHODS):
            r = t[m]; n = r["converged"]
            if n:
                L.append(f"{ex if j == 0 else ''} & {m} & {n}/{r['runs']} & ${r['iterations'][0]:.1f} \\pm {r['iterations'][1]:.1f}$ & "
                         f"${r['scp_time_s'][0]:.2f} \\pm {r['scp_time_s'][1]:.2f}$ & ${r['objective'][0]:.1f} \\pm {r['objective'][1]:.1f}$ & {r['max_violation'][0]:.1e} \\\\")
            else:
                L.append(f"{ex if j == 0 else ''} & {m} & {n}/{r['runs']} & -- & -- & -- & -- \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{Dispersed guesses in the {S['name']}: converged runs out of 21, mean $\pm$ standard deviation of the iterations, SCP time, and objective, and mean maximum violation, over the converged runs.}}",
          rf"\label{{tab:ch1-dispersed-{key}}}", r"\end{table}", ""]
    return L

def sweep_table():
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l" + "c" * len(SWEEP_STEPS) + "}", r"\toprule",
         r"\textbf{Problem} & " + " & ".join(f"$s_{{\\mathrm{{dual}}}}={g:g}$" for g in SWEEP_STEPS) + r" \\", r"\midrule"]
    for ex in EXAMPLES:
        t = load(ex, "sweep_term", "summary.json")
        cells = []
        for g in SWEEP_STEPS:
            r = None if t is None else t.get(f"{g:g}")
            cells.append("--" if r is None else (f"{r['iterations']}" if r["converged"] else "no"))
        L.append(f"{ex} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Algorithm Variant~1 in the terminal-buffered setting, nominal guess: iterations to convergence for each dual step (no: not converged within 2000 iterations).}",
          r"\label{tab:ch1-sweep}", r"\end{table}"]
    return L

TUNED = [("Quadrotor", "std", "dispersed_tuned", "Variant 3a", r"$s_x=0.2$"),
         ("Unicycle", "std", "dispersed_tuned", "Variant 2b", r"$s_x=1$, $\kappaeps=0.1$")]

def tuned_table():
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lllccccc}", r"\toprule",
         r"\textbf{Problem} & \textbf{Setting} & \textbf{Variant} & \textbf{Changed setting} & \textbf{Common} & \textbf{Tuned} & \textbf{Iterations} & \textbf{Max.\ viol.} \\", r"\midrule"]
    for ex, key, sub, v, changed in TUNED:
        c = load(ex, SETTINGS[key]["dispersed"], "stats.json")[v]; t = load(ex, sub, "stats.json")[v]
        L.append(f"{ex} & {'standard' if key == 'std' else 'terminal-buffered'} & {v} & {changed} & {c['converged']}/{c['runs']} & {t['converged']}/{t['runs']} & "
                 f"${t['iterations'][0]:.1f} \\pm {t['iterations'][1]:.1f}$ & {t['max_violation'][0]:.1e} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{Failing variants rerun with one changed setting: converged runs at the common and the tuned setting, and iterations (mean $\pm$ standard deviation) and mean maximum violation of the tuned runs.}",
          r"\label{tab:ch1-tuned}", r"\end{table}"]
    return L

lines = sweep_table() + nominal_table("std") + dispersed_table("std") + nominal_table("term") + dispersed_table("term") + tuned_table()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print("wrote", OUT)
