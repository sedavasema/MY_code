# -*- coding: utf-8 -*-
"""
utils/data_manager.py
- خواندن/نوشتن امن JSON برای داشبورد
- لود داده‌های مشتریان و نتایج آخرین اجرا
- مدیریت آرشیو اسنپ‌شات‌ها در data/archive/

نکته‌ی نسخه‌ی جدید: ساختار نتایج دیگر یک راه‌حل تکی (scalar fitness) نیست،
بلکه یک جبهه‌ی پارتو (pareto_front) با بردار ۴هدفه (profit/energy/slav/
unavailability) است. توابع این فایل عمداً agnostic نسبت به الگوریتم نگه
داشته شده‌اند تا وقتی PSO/ACO/هیبرید بعداً (در صورت توجیه تجربی) اضافه
شدند، نیازی به تغییر این فایل نباشد.
"""
from __future__ import annotations
from typing import Any, Dict, List, Tuple
from pathlib import Path
import json, shutil, time

# ---------- محاسبه ریشه پروژه به صورت مطلق ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------- مسیرهای ثابت پروژه ----------
DATA_DIR = PROJECT_ROOT / "data"
LATEST   = DATA_DIR / "latest"
ARCHIVE  = DATA_DIR / "archive"
CUSTOMERS_FILE = DATA_DIR / "customers.json"

LATEST.mkdir(parents=True, exist_ok=True)
ARCHIVE.mkdir(parents=True, exist_ok=True)

OPT_CFG   = LATEST / "optimization_config.json"
OPT_STAT  = LATEST / "optimization_status.json"
# نکته: این فایل قبلاً "hybrid_results.json" بود؛ چون فعلاً فقط NSGA-II
# فعال است (نه هیبرید)، به یک نام کلی‌تر تغییر کرد. برای سازگاری با کدهای
# قدیمی، مسیر قدیمی هم به همین فایل اشاره می‌کند.
LATEST_RESULT = LATEST / "latest_algorithm_result.json"
HYBRID = LATEST_RESULT  # نام مستعار قدیمی، برای سازگاری با کد قبلی
ALG_COMP  = LATEST / "algorithm_comparison.json"
SYSTEM_HEALTH = LATEST / "system_health.json"


def _read_json(p: Path) -> Any:
    if not p.exists():
        return {} if p.suffix == ".json" else None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(p: Path, data: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_data() -> Dict[str, Any]:
    """
    خروجی:
      {
        "customers": [...],            # از data/customers.json (شامل size_gb، tier)
        "config": {...},               # data/latest/optimization_config.json
        "status": {...},               # data/latest/optimization_status.json
        "latest_result": {...},        # data/latest/latest_algorithm_result.json (جبهه‌ی پارتو + خلاصه)
        "system_health": {...},
      }
    """
    customers = _read_json(CUSTOMERS_FILE)
    if isinstance(customers, dict) and "customers" in customers:
        customers = customers["customers"]
    if not isinstance(customers, list):
        customers = []

    config = _read_json(OPT_CFG)
    status = _read_json(OPT_STAT)
    latest_result = _read_json(LATEST_RESULT)
    system_health = _read_json(SYSTEM_HEALTH)

    # اگر نتیجه‌ای هنوز اجرا نشده، مقادیر پیش‌فرض معنادار (نه صفر مطلق) برای UI
    if isinstance(latest_result, dict) and "summary" in latest_result:
        summary = latest_result["summary"]
        if all(v == 0 for v in summary.values() if isinstance(v, (int, float))):
            summary.update({
                "front_size": 1,
                "best_profit": 0.0,
                "min_energy": 0.0,
                "min_slav": 0.0,
                "min_unavailability": 0.0,
                "execution_time": 0.0,
            })

    return {
        "customers": customers,
        "config": config,
        "status": status,
        "latest_result": latest_result,
        "system_health": system_health,
    }


def load_algorithm_comparison() -> Dict[str, Any]:
    """داده‌های تب مقایسه الگوریتم‌ها. اگر وجود نداشت، اسکلت خالی برمی‌گرداند."""
    data = _read_json(ALG_COMP)
    if not isinstance(data, dict):
        data = {"algorithms": [], "metrics": {}}
    data.setdefault("algorithms", [])
    data.setdefault("metrics", {})
    return data


def save_algorithm_comparison(data: Dict[str, Any]) -> None:
    _write_json(ALG_COMP, data or {})


def archive_latest_snapshot(note: str = "") -> Path:
    """یک فولدر تاریخ‌دار داخل data/archive/ می‌سازد و فایل‌های latest را کپی می‌کند."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = ARCHIVE / ts
    dst.mkdir(parents=True, exist_ok=True)
    for f in (OPT_CFG, OPT_STAT, LATEST_RESULT, ALG_COMP, SYSTEM_HEALTH):
        if f.exists():
            shutil.copy2(str(f), str(dst / f.name))
    if note:
        (dst / "README.txt").write_text(note, encoding="utf-8")
    return dst


def get_latest_paths() -> Dict[str, str]:
    return {
        "config":   str(OPT_CFG.resolve()),
        "status":   str(OPT_STAT.resolve()),
        "result":   str(LATEST_RESULT.resolve()),
        "compare":  str(ALG_COMP.resolve()),
        "customers": str(CUSTOMERS_FILE.resolve()),
        "archive":  str(ARCHIVE.resolve()),
        "system_health": str(SYSTEM_HEALTH.resolve()),
    }