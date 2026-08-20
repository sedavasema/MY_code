# -*- coding: utf-8 -*-
# utils/sla_metrics.py
# استانداردسازی محاسبه‌ی OTF / PDM / SLAV / ESV با امضای پایدار
# این فایل بدون وابستگی به UI وب نوشته شده و برای اجرا در CLI مناسب است.

from __future__ import annotations
from typing import Any, Dict, Iterable, List, Sequence, Tuple, Union, Optional

# numpy اختیاری است؛ اگر نبود، با پیاده‌سازی پایتونی ادامه می‌دهیم.
try:
    import numpy as np
    _HAS_NUMPY = True
except Exception:  # pragma: no cover
    _HAS_NUMPY = False


Number = Union[int, float]
PMHistory = Union[
    List[Number],               # یک PM در طول زمان
    List[List[Number]],         # لیستی از PMها؛ هرکدام لیستی از نمونه‌ها
    Dict[Any, List[Number]],    # دیکشنری: pm_id -> سری زمان
    "np.ndarray"                # 1D یا 2D
]


def _to_2d(history: PMHistory) -> Tuple[List[List[float]], int, int]:
    """
    تاریخچه‌ی utilization را به ماتریس 2بعدی [pm, t] تبدیل می‌کند.
    خروجی: (matrix, pm_count, time_steps)
    """
    if history is None:
        return [[]], 0, 0

    # numpy array
    if _HAS_NUMPY and isinstance(history, np.ndarray):
        arr = history.astype(float)
        if arr.ndim == 1:
            return [arr.tolist()], 1, int(arr.shape[0])
        elif arr.ndim == 2:
            pm_count = int(arr.shape[0])
            time_steps = int(arr.shape[1])
            return [arr[i, :].tolist() for i in range(pm_count)], pm_count, time_steps
        else:
            raise ValueError("pm_util_history ndarray باید 1D یا 2D باشد.")

    # dict: pm_id -> list
    if isinstance(history, dict):
        keys = list(history.keys())
        series_list: List[List[float]] = []
        time_len = None
        for k in keys:
            s = history[k]
            if not isinstance(s, Sequence):
                raise ValueError("هر مقدار در دیکشنری pm_util_history باید sequence باشد.")
            sf = [float(x) for x in s]
            if time_len is None:
                time_len = len(sf)
            else:
                time_len = min(time_len, len(sf))
            series_list.append(sf)
        if time_len is None:
            return [[]], 0, 0
        series_list = [s[:time_len] for s in series_list]
        return series_list, len(series_list), time_len

    # list-like
    if isinstance(history, Sequence) and (len(history) == 0 or isinstance(history[0], (int, float))):
        s = [float(x) for x in (history or [])]
        return [s], 1, len(s)

    if isinstance(history, Sequence) and isinstance(history[0], Sequence):
        series_list = []
        time_len = None
        for s in history:
            sf = [float(x) for x in s]
            if time_len is None:
                time_len = len(sf)
            else:
                time_len = min(time_len, len(sf))
            series_list.append(sf)
        if time_len is None:
            return [[]], 0, 0
        series_list = [s[:time_len] for s in series_list]
        return series_list, len(series_list), time_len

    raise ValueError("ساختار pm_util_history ناشناخته است؛ از list، list of lists، dict یا ndarray استفاده کنید.")


def _count_overload_events(over_mask: List[List[bool]]) -> int:
    """
    شمارش رخداد «ورود به اضافه‌بار» (transition از False→True) برای هر PM.
    """
    events = 0
    for row in over_mask:
        prev = False
        for state in row:
            if (not prev) and state:
                events += 1
            prev = state
    return events


def compute_otf_pdm_slav_esv(
    pm_util_history: PMHistory,
    pm_capacity_threshold: Number,
    energy_kwh_total: Number,
    migration_time_s: Optional[Number],
    expected_migrations_per_overload: Optional[Number],
    *,
    horizon_s: Optional[Number] = None,
    sample_interval_s: Optional[Number] = None,
    **kwargs
) -> Dict[str, float]:
    """
    محاسبه‌ی شاخص‌های SLA/انرژی با امضای پایدار.

    پارامترها
    ---------
    pm_util_history:
        ماتریس/دیکشنری/لیست از utilization (0..1 یا درصد). شکل نهایی به (pm, time) نرمال می‌شود.
    pm_capacity_threshold:
        آستانه‌ی اضافه‌بار (مثلاً 0.8 برای 80%).
    energy_kwh_total:
        انرژی کل مصرف‌شده طی افق تحلیل (kWh).
    migration_time_s:
        زمان تقریبی هر مهاجرت (ثانیه). اگر None باشد از 30s استفاده می‌شود.
    expected_migrations_per_overload:
        انتظار تعداد مهاجرت در هر رخداد اضافه‌بار. اگر None باشد 1.0 استفاده می‌شود.
    horizon_s (اختیاری):
        افق زمانی کل تحلیل (ثانیه). اگر None باشد، و sample_interval_s معلوم باشد، horizon = steps * sample_interval_s،
        وگرنه پیش‌فرض 3600s (1 ساعت).
    sample_interval_s (اختیاری):
        بازه‌ی نمونه‌برداری دیتا (ثانیه) برای تخمین horizon_s در صورت نبود آن.

    خروجی
    -----
    dict شامل:
        - OTF  : Overload Time Fraction   (0..1)
        - PDM  : Probability of (migration-induced) Disruption (0..1)
        - SLAV : SLA Violation Rate       (0..1)
        - ESV  : Energy-Scaled Violation  (= SLAV * energy_kwh_total)
    """
    # پیش‌فرض‌ها/ایمن‌سازی
    thr = float(pm_capacity_threshold)
    mig_s = 30.0 if (migration_time_s is None) else float(migration_time_s)
    exp_mig = 1.0 if (expected_migrations_per_overload is None) else float(expected_migrations_per_overload)

    matrix, pm_count, time_steps = _to_2d(pm_util_history)
    if pm_count == 0 or time_steps == 0:
        return {"OTF": 0.0, "PDM": 0.0, "SLAV": 0.0, "ESV": 0.0}

    # اگر horizon_s داده نشده، از نمونه‌ها تخمین بزن
    if horizon_s is None:
        if sample_interval_s is not None:
            horizon_s = float(sample_interval_s) * float(time_steps)
        else:
            horizon_s = 3600.0

    # اگر ورودی‌ها به درصد آمده باشند (>1)، به 0..1 نرمال کنیم
    def _maybe_normalize_row(row: List[float]) -> List[float]:
        if not row: return row
        avg = sum(row) / len(row)
        if avg > 1.0:
            return [x / 100.0 for x in row]
        return row

    matrix = [_maybe_normalize_row(r) for r in matrix]

    # ماسک اضافه‌بار
    over_mask: List[List[bool]] = [[(v >= thr) for v in r] for r in matrix]
    total_samples = pm_count * time_steps
    over_count = sum(1 for r in over_mask for b in r if b)
    otf = (over_count / float(total_samples)) if total_samples > 0 else 0.0

    # رخدادهای ورود به اضافه‌بار
    overload_events = _count_overload_events(over_mask)

    # مدل ساده‌ی PDM
    eps = 1e-12
    raw_pdm = float(overload_events) * exp_mig * (mig_s / max(float(horizon_s), eps))
    pdm = max(0.0, min(1.0, raw_pdm))

    # ترکیب اشباع‌شونده‌ی OTF و PDM
    slav = otf + pdm - otf * pdm
    slav = max(0.0, min(1.0, slav))

    # مقیاس‌دهی انرژی برای ESV
    try:
        energy_total = float(energy_kwh_total)
    except Exception:
        energy_total = 0.0
    esv = float(slav) * energy_total

    return {
        "OTF": otf, "PDM": pdm, "SLAV": slav, "ESV": esv,
        "overload_events": float(overload_events), "pm_count": float(pm_count), "time_steps": float(time_steps),
        "total_samples": float(total_samples), "capacity_threshold": thr, "horizon_s": float(horizon_s),
        "migration_time_s": mig_s, "expected_migrations_per_overload": exp_mig,
    }