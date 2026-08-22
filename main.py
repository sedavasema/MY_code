# -*- coding: utf-8 -*-
# main.py — رانر خط‌فرمانی (نسخه‌ی MVP: فقط NSGA-II)
"""
نکته‌ی مهم نسبت به نسخه‌ی قبلی: طبق تصمیم استراتژیک پروژه (به‌جای شروع
مستقیم با هیبرید سه‌الگوریتمی)، فعلاً فقط NSGA-II در RUN_ORDER فعال است.
PSO/ACO/Hybrid در ALGO_MAP نگه داشته شده‌اند اما از چرخه‌ی اجرا خارج شده‌اند
تا اگر شواهد تجربی (همگرایی زودرس یا نقض مکرر قیود در NSGA-II) این افزودن
را توجیه کرد، به‌سادگی به RUN_ORDER بازگردانده شوند.
"""
from __future__ import annotations
import argparse, importlib, json, os, sys, time
from datetime import datetime
from typing import Any, Dict, List, Tuple
from dataclasses import asdict

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import settings as S
from utils import data_manager as DM
from core.settings_manager import load_settings

RESULTS_BASE = os.path.join(ROOT, S.settings.EXPERIMENTS.save_path)

# --- نگاشت ماژول/کلاس الگوریتم‌ها ---
ALGO_MAP: Dict[str, Tuple[str, str]] = {
    "nsga2": ("algorithms.nsga2_optimizer", "NSGA2Optimizer"),
    "nsga3": ("algorithms.nsga3_optimizer", "NSGA3Optimizer"),
    "mopso": ("algorithms.mopso_optimizer", "MOPSOOptimizer"),
    "moaco": ("algorithms.moaco_optimizer", "MOACOOptimizer"), 
}

# --- ترتیب اجرای الگوریتم‌ها ---
RUN_ORDER = ["nsga2", "nsga3", "mopso", "moaco"]


def import_optimizer(algo_name: str):
    module_name, class_name = ALGO_MAP[algo_name]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_effective_config() -> Dict[str, Any]:
    """
    1) خواندن optimization_config.json از data/latest
    2) اِعمال آن روی settings.py
    3) لود/نرمال تنظیمات پایدار (config/settings.json)
    4) برگرداندن یک دیکشنری کامل برای create_system_model
    """
    all_latest = DM.load_data()
    cfg_json = all_latest.get("config", {}) or {}
    S.override_with_json(cfg_json)
    _ = load_settings()

    sysconf: Dict[str, Any] = asdict(S.settings.SYSTEM)
    fitconf: Dict[str, Any] = asdict(S.settings.FITNESS)

    sysconf.update({
        "ENERGY_PRICE":            float(fitconf.get("energy_price", 0.08)),
        "SLA_OVERLOAD_THRESHOLD":  float(fitconf.get("sla_overload_threshold", 0.90)),
        "SLA_MIGRATION_TIME_S":    float(fitconf.get("sla_migration_time_s", 3.0)),
        "SLA_EXPECTED_MIG_PER_OVERLOAD": float(fitconf.get("sla_expected_mig_per_overload", 1.0)),
        "SLA_HORIZON_S":           float(fitconf.get("sla_horizon_s", 3600.0)),
        "NETWORK_COST_WEIGHT":     float(fitconf.get("network_cost_weight", 0.01)),
        "MIGRATION_UNIT_COST":     float(fitconf.get("migration_unit_cost", 0.5)),
        "SAMPLE_INTERVAL_S":       float(cfg_json.get("SAMPLE_INTERVAL_S", 1.0)),
        "energy_source_mix":       dict(S.settings.SYSTEM.energy_source_mix),
    })
    return sysconf


def create_system_model(config: Dict[str, Any]):
    from core.system import create_system_model as _create
    return _create(config)


def _summarize_pareto_front(pareto_front: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    خلاصه‌ای از جبهه‌ی پارتو برای نمایش سریع در داشبورد/وضعیت.
    توجه: این یک انتخاب واحد از راه‌حل نیست — جبهه‌ی کامل در فایل نتیجه
    ذخیره می‌شود؛ این فقط برای گزارش سریع (dashboard) است.
    """
    if not pareto_front:
        return {"front_size": 0, "best_profit": 0.0, "min_energy": 0.0,
                "min_slav": 0.0, "min_unavailability": 0.0}

    objectives = [p["objectives"] for p in pareto_front]
    return {
        "front_size": len(pareto_front),
        "best_profit": max(o.get("profit", 0.0) for o in objectives),
        "min_energy": min(o.get("energy", float("inf")) for o in objectives),
        "min_slav": min(o.get("slav", float("inf")) for o in objectives),
        "min_unavailability": min(o.get("unavailability", float("inf")) for o in objectives),
    }


def run_one_algorithm(algo_name: str, config: Dict[str, Any], out_dir: str, seed: int) -> Dict[str, Any]:
    print(f"\n{'='*50}")
    print(f"[INFO] Starting algorithm: {algo_name.upper()}")
    print(f"{'='*50}")

    system = create_system_model(config)
    Optimizer = import_optimizer(algo_name)

    algo_cfg_key = {"nsga2": "nsga2",
                    "nsga3": "nsga3",
                    "mopso": "pso",
                    "moaco": "aco"
                    }.get(algo_name, algo_name)
    algo_kwargs = getattr(S.settings.ALGORITHMS, algo_cfg_key, {}) if hasattr(S.settings.ALGORITHMS, algo_cfg_key) else {}
    optimizer = Optimizer(system, seed=seed, **{f"{algo_cfg_key}_cfg": algo_kwargs})

    t0 = time.time()
    result = optimizer.optimize()
    result.setdefault("name", algo_name)
    result.setdefault("execution_time", time.time() - t0)

    with open(os.path.join(out_dir, f"result_{algo_name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    summary = _summarize_pareto_front(result.get("pareto_front", []))

    status = {
        "algo": algo_name,
        "seed": seed,
        "status": "completed",
        "run_dir": out_dir,
        "completed_at": datetime.now().isoformat(),
        "summary": summary,
        "execution_time": result.get("execution_time"),
    }
    DM._write_json(DM.OPT_STAT, status)

    # سلامت سیستم بر اساس diagnostics بهترین راه‌حل سود جبهه‌ی پارتو (اگر موجود)
    best_diag = {}
    if result.get("pareto_front"):
        best = max(result["pareto_front"], key=lambda p: p["objectives"].get("profit", 0.0))
        best_diag = best.get("diagnostics", {})
    system_health = {
        "timestamp": datetime.now().isoformat(),
        "active_pms": best_diag.get("active_pms"),
        "carbon_footprint": best_diag.get("carbon_footprint"),
        "sla_info": best_diag.get("sla_info"),
    }
    DM._write_json(DM.SYSTEM_HEALTH, system_health)

    latest_result = {"algorithm": algo_name, "summary": summary, "pareto_front_size": len(result.get("pareto_front", []))}
    DM._write_json(DM.LATEST_RESULT, latest_result)

    print(f"[OK ] {algo_name.upper()} finished in {result.get('execution_time', 0):.3f}s, "
          f"pareto front size={summary['front_size']}, best_profit={summary['best_profit']:.2f}")
    return result


def compare_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    مقایسه‌ی الگوریتم‌ها بر اساس خلاصه‌ی جبهه‌ی پارتو هرکدام.
    توجه: با فعال‌بودن فقط NSGA-II، این تابع فعلاً یک عضوی است؛ اما ساختار
    آن برای بازگشت آینده‌ی چند-الگوریتمی (هیبرید/PSO/ACO) حفظ شده است.
    """
    ranking = []
    metrics_map = {}
    for r in results:
        name = r.get("name")
        summary = _summarize_pareto_front(r.get("pareto_front", []))
        ranking.append({"name": name, **summary, "execution_time": r.get("execution_time")})
        metrics_map[name] = summary

    ranking.sort(key=lambda x: x["best_profit"], reverse=True)

    summary_out = {
        "ordered_by": "best_profit(desc)",
        "ranking": ranking,
    }
    DM.save_algorithm_comparison({"algorithms": [r.get("name") for r in results], "metrics": metrics_map})
    return summary_out


def main():
    parser = argparse.ArgumentParser(description="Experiment Runner (MVP: NSGA-II only)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility")
    parser.add_argument("--runs", type=int, default=1, help="Repeat runs per algorithm")
    args = parser.parse_args()

    out_dir = os.path.join(RESULTS_BASE, timestamp())
    ensure_dir(out_dir)

    effective_cfg = build_effective_config()

    print(f"[INFO] ===================== EXPERIMENT START =====================")
    print(f"[INFO] Output directory: {out_dir}")
    print(f"[INFO] Algorithms to run (in order): {RUN_ORDER}")
    print(f"[INFO] Base seed: {args.seed} | Runs per algo: {args.runs}")
    print(f"[INFO] ============================================================")

    all_results: List[Dict[str, Any]] = []
    for algo in RUN_ORDER:
        for k in range(args.runs):
            sd = args.seed + k
            res = run_one_algorithm(algo, effective_cfg, out_dir, sd)
            all_results.append(res)

    print(f"\n{'='*50}")
    print("[INFO] Generating combined results and comparison...")
    summary = compare_results(all_results)
    with open(os.path.join(out_dir, "combined_results.json"), "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp(), "summary": summary, "results": all_results}, f, ensure_ascii=False, indent=2)
    print("[OK ] Combined results saved.")

    DM.archive_latest_snapshot(note=f"Run archived at {out_dir}")

    print(f"\n{'='*50}")
    print("[DONE] Experiment completed successfully!")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()