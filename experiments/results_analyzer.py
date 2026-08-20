# -*- coding: utf-8 -*-
# experiments/results_analyzer.py
# تحلیل نتایج اجراها: نمودار/گزارش + به‌روزرسانی data/latest/algorithm_comparison.json
# نسخه نهایی و پالایش‌شده با تمرکز بر خوانایی، پایداری و قابلیت نگهداری.

from __future__ import annotations
import argparse
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# پیکربندی لاگر برای خروجی‌های واضح
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ---------- مسیرهای ثابت و پیکربندی ----------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_BASE = PROJECT_ROOT / "experiments" / "experiment_results"
LATEST_DIR = PROJECT_ROOT / "data" / "latest"
RESULTS_BASE.mkdir(parents=True, exist_ok=True)
LATEST_DIR.mkdir(parents=True, exist_ok=True)

# پیکربندی‌های مربوط به نمودارها برای حفظ یکپارچگی بصری
PLOT_CONFIG = {
    "figsize": (12, 7),  # کمی بزرگتر برای خوانایی بهتر
    "dpi": 140,
    "font_family_en": "DejaVu Sans",
    "font_family_fa": "Vazirmatn",
    "bar_width_single": 0.4,
    "bar_width_multi": 0.6,
    "color_palette": ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'],
}

# ---------- تعریف ساختار داده‌ها ----------
@dataclass
class ResultData:
    """
    یک ساختار داده استاندارد و قابل اعتماد برای نگهداری نتایج یک الگوریتم.
    این کلاس با استفاده از متد from_dict، قابلیت تبدیل دیکشنری‌های JSON مختلف را دارد.
    """
    name: str
    total_cost: Optional[float] = None
    energy: Optional[float] = None
    profit: Optional[float] = None
    sla: Optional[float] = None
    execution_time: Optional[float] = None
    history: Optional[List[float]] = field(default_factory=list)

    @staticmethod
    def from_dict(res_dict: Dict[str, Any]) -> "ResultData":
        """
        یک متد کارخانه (factory method) برای ساخت نمونه ResultData از یک دیکشنری.
        این متد به صورت هوشمندانه مقادیر را از ساختارهای مختلف JSON استخراج می‌کند.
        """
        name = res_dict.get("name") or res_dict.get("algo") or "unknown"
        exec_time = res_dict.get("execution_time") or (res_dict.get("meta") or {}).get("elapsed_sec")

        def get_metric(keys: List[str]) -> Optional[float]:
            """یک متریک را با بررسی چندین کلید ممکن استخراج می‌کند."""
            for key in keys:
                if key in res_dict and isinstance(res_dict[key], (int, float)):
                    return float(res_dict[key])
                # بررسی دیکشنری تودرتو fitness
                if 'fitness' in res_dict and isinstance(res_dict['fitness'], dict) and key in res_dict['fitness']:
                    return float(res_dict['fitness'][key])
                # بررسی دیکشنری تودرتو best_objectives
                if 'best_objectives' in res_dict and isinstance(res_dict['best_objectives'], dict) and key in res_dict['best_objectives']:
                    return float(res_dict['best_objectives'][key])
            return None

        # استخراج سری زمانی همگرایی
        history = None
        for key in ["convergence_history", "convergence", "fitness_history", "best_fitness_per_gen"]:
            series = res_dict.get(key)
            if isinstance(series, list) and len(series) >= 2 and all(isinstance(x, (int, float)) for x in series):
                history = [float(v) for v in series]
                break
        
        return ResultData(
            name=name,
            total_cost=get_metric(["total_cost", "cost"]),
            energy=get_metric(["energy_cost_total", "energy", "total_energy"]),
            profit=get_metric(["profit_total", "profit"]),
            sla=get_metric(["sla", "sla_violation"]),
            execution_time=exec_time,
            history=history
        )

    def has_valid_metric(self, metric_name: str) -> bool:
        """بررسی می‌کند که آیا یک متریک معتبر (non-None) دارد یا خیر."""
        return getattr(self, metric_name, None) is not None


# ---------- توابع کمکی RTL و فونت ----------
def _has_rtl(text: str) -> bool:
    """بررسی می‌کند که آیا متن حاوی کاراکترهای راست‌به‌چپ است."""
    return any('\u0600' <= ch <= '\u06FF' or '\u0750' <= ch <= '\u077F' or '\u08A0' <= ch <= '\u08FF' for ch in str(text))

# تلاش برای وارد کردن کتابخانه‌های لازم برای رسم نمودار
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg") # تنظیم برای استفاده در محیط بدون GUI

    def _rtl(text: str) -> str:
        """متن را برای نمایش صحیح فارسی پردازش می‌کند."""
        return get_display(arabic_reshaper.reshape(str(text))) if _has_rtl(text) else str(text)

    def _get_font_properties(is_rtl: bool):
        """یک شیء FontProperties بر اساس نیاز به زبان فارسی یا انگلیسی برمی‌گرداند."""
        font_name = PLOT_CONFIG["font_family_fa"] if is_rtl else PLOT_CONFIG["font_family_en"]
        if font_name in {f.name for f in fm.fontManager.ttflist}:
            return fm.FontProperties(family=font_name)
        return None

except ImportError:
    logger.warning("Matplotlib, arabic_reshaper, or python-bidi not found. Plotting features will be disabled.")
    plt = None
    _rtl = lambda s: s
    _get_font_properties = lambda is_rtl: None


# ---------- کلاس رسم نمودار ----------
class Plotter:
    """کلاسی برای مدیریت رسم نمودارها با پشتیبانی کامل از زبان فارسی و سفارشی‌سازی."""
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.enabled = plt is not None
        if not self.enabled:
            logger.error("Matplotlib is not available. All plotting functionalities are disabled.")

    def _set_text(self, element, text: str, kind: str):
        """متن (عنوان، برچسب محور) را با فونت مناسب تنظیم می‌کند."""
        fp = _get_font_properties(_has_rtl(text))
        if kind == "title":
            element.set_title(_rtl(text), fontproperties=fp, fontsize=14, pad=20)
        elif kind == "ylabel":
            element.set_ylabel(_rtl(text), fontproperties=fp, fontsize=12)
        elif kind == "xlabel":
            element.set_xlabel(_rtl(text), fontproperties=fp, fontsize=12)

    def plot_metric_bar(self, results: List[ResultData], metric_key: str, title: str, filename: str, ylabel: str) -> Optional[str]:
        """رسم نمودار میله‌ای زیبا و خوانا برای یک متریک خاص."""
        if not self.enabled:
            return None
        
        valid_data = [(r.name, getattr(r, metric_key)) for r in results if r.has_valid_metric(metric_key)]
        if not valid_data:
            logger.warning(f"No valid data for metric '{metric_key}' to plot.")
            return None

        names, values = zip(*valid_data)
        fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])
        x_pos = list(range(len(values)))
        
        # انتخاب رنگ از پالت رنگی
        colors = PLOT_CONFIG["color_palette"][:len(values)]
        width = PLOT_CONFIG["bar_width_single"] if len(values) == 1 else PLOT_CONFIG["bar_width_multi"]
        
        bars = ax.bar(x_pos, values, width=width, color=colors, edgecolor='black', linewidth=0.8)
        
        # تنظیمات محور x
        ax.set_xticks(x_pos)
        ax.set_xticklabels([_rtl(n) for n in names], rotation=15, ha='right', fontproperties=_get_font_properties(True))
        if len(values) == 1:
            ax.set_xlim(-0.6, 0.6)
        
        ax.margins(y=0.1)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        self._set_text(ax, title, "title")
        self._set_text(ax, ylabel, "ylabel")
        
        # اضافه کردن مقدار عددی روی هر میله
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, yval + (max(values) * 0.01), f"{yval:.2f}", ha="center", va="bottom")

        out_path = self.run_dir / filename
        fig.tight_layout(pad=3.0)
        fig.savefig(out_path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Successfully saved plot: {out_path}")
        return str(out_path)

    def plot_convergence(self, results: List[ResultData]) -> Optional[str]:
        """رسم نمودار همگرایی برای مقایسه عملکرد الگوریتم‌ها در طول زمان."""
        if not self.enabled:
            return None
            
        fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])
        has_series = False
        for i, r in enumerate(results):
            if r.history:
                color = PLOT_CONFIG["color_palette"][i % len(PLOT_CONFIG["color_palette"])]
                ax.plot(range(1, len(r.history) + 1), r.history, label=r.name, marker='', linestyle='-', color=color, linewidth=2)
                has_series = True
        
        if not has_series:
            plt.close(fig)
            logger.warning("No convergence history data found to plot.")
            return None

        self._set_text(ax, "تکرار/نسل", "xlabel")
        self._set_text(ax, "بهترین مقدار (Fitness/Cost)", "ylabel")
        self._set_text(ax, "نمودار همگرایی", "title")
        
        ax.legend(prop=_get_font_properties(False), loc='best')
        ax.grid(True, linestyle="--", alpha=0.3)
        
        out_path = self.run_dir / "convergence_chart.png"
        fig.tight_layout(pad=3.0)
        fig.savefig(out_path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Successfully saved convergence plot: {out_path}")
        return str(out_path)


# ---------- کلاس تحلیلگر نتایج ----------
class ResultsAnalyzer:
    """کلاس اصلی برای مدیریت فرآیند کامل تحلیل نتایج."""
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.plotter = Plotter(run_dir)
        self.results: List[ResultData] = []
        self.summary: Dict[str, Any] = {}

    def load_and_process_data(self):
        """خواندن و پردازش فایل‌های JSON نتایج با مدیریت خطا."""
        logger.info(f"Loading results from: {self.run_dir}")
        combined_file = self.run_dir / "combined_results.json"
        
        if combined_file.exists():
            self._load_from_combined_file(combined_file)
        else:
            self._load_from_individual_files()
        
        # فیلتر کردن نتایج نامعتبر
        self.results = [r for r in self.results if any(r.has_valid_metric(m) for m in ["total_cost", "energy", "profit", "sla"])]
        if not self.results:
            logger.error("No valid results found to analyze after processing.")
            raise ValueError("Analysis cannot proceed without valid result data.")
        logger.info(f"Successfully loaded and processed {len(self.results)} valid results.")

    def _load_from_combined_file(self, file_path: Path):
        """بارگذاری داده‌ها از فایل ترکیبی `combined_results.json`."""
        try:
            with file_path.open("r", encoding="utf-8") as f:
                obj = json.load(f)
            self.summary = obj.get("summary", {})
            for r in obj.get("results", []):
                self.results.append(ResultData.from_dict(r))
        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode combined JSON file: {e}. Falling back to individual files.")
            self._load_from_individual_files()

    def _load_from_individual_files(self):
        """بارگذاری داده‌ها از فایل‌های جداگانه `result_*.json`."""
        for fp in sorted(self.run_dir.glob("result_*.json")):
            try:
                with fp.open("r", encoding="utf-8") as f:
                    obj = json.load(f)
                self.results.append(ResultData.from_dict(obj))
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed result file {fp.name}: {e}")

    def generate_visualizations(self) -> Dict[str, Optional[str]]:
        """تولید تمام نمودارهای ممکن و بازگرداندن مسیر آن‌ها."""
        logger.info("Generating visualization artifacts...")
        artifacts = {}
        artifacts["comparison_chart.png"] = self.plotter.plot_metric_bar(
            self.results, "total_cost", "مقایسهٔ هزینهٔ کل", "comparison_chart.png", "هزینه (واحد پول)"
        )
        artifacts["energy_chart.png"] = self.plotter.plot_metric_bar(
            self.results, "energy", "مقایسهٔ انرژیِ کل", "energy_chart.png", "انرژی (kWh)"
        )
        artifacts["profit_chart.png"] = self.plotter.plot_metric_bar(
            self.results, "profit", "مقایسهٔ سود کل", "profit_chart.png", "سود (واحد پول)"
        )
        artifacts["sla_chart.png"] = self.plotter.plot_metric_bar(
            self.results, "sla", "مقایسهٔ نرخ نقض SLA", "sla_chart.png", "نرخ نقض (کمتر بهتر)"
        )
        artifacts["convergence_chart.png"] = self.plotter.plot_convergence(self.results)
        return artifacts

    def generate_reports(self, artifacts: Dict[str, Optional[str]]):
        """تولید گزارش‌های متنی و JSON."""
        logger.info("Generating analysis reports...")
        # گزارش JSON
        report = {
            "generated_at": datetime.now().isoformat(),
            "run_dir": str(self.run_dir),
            "results": [r.__dict__ for r in self.results],
            "summary_from_run": self.summary,
            "artifacts": {k: v for k, v in artifacts.items() if v is not None},
        }
        (self.run_dir / "analysis_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Generated analysis_report.json")

        # گزارش متنی
        lines = ["گزارش تحلیلی نتایج اجرا", f"مسیر اجرا: {self.run_dir}", "", "خلاصه‌ی الگوریتم‌ها:"]
        for r in self.results:
            lines.append(f"- {r.name}: هزینه={r.total_cost} | انرژی={r.energy} | SLA={r.sla} | سود={r.profit} | زمان={r.execution_time}s")
        
        lines += ["", "فایل‌های تولید شده:"]
        for name, path in artifacts.items():
            if path:
                lines.append(f"- {name}: {path}")
        
        (self.run_dir / "analysis_report.txt").write_text("\n".join(lines), encoding="utf-8")
        logger.info("Generated analysis_report.txt")

    def update_latest_comparison(self):
        """به‌روزرسانی فایل مقایسه الگوریتم‌ها در data/latest."""
        logger.info("Updating latest algorithm comparison file...")
        payload = {
            "updated_at": datetime.now().isoformat(),
            "algorithms": [r.name for r in self.results],
            "metrics": {
                r.name: {
                    "total_cost": r.total_cost,
                    "energy_cost_total": r.energy,
                    "sla": r.sla,
                    "profit_total": r.profit,
                } for r in self.results
            }
        }
        try:
            from utils import data_manager as _DM
            if hasattr(_DM, "save_algorithm_comparison"):
                _DM.save_algorithm_comparison(payload)
                logger.info("Successfully updated latest comparison via data_manager.")
                return
        except Exception as e:
            logger.warning(f"Failed to update via data_manager: {e}. Falling back to direct write.")
        
        (LATEST_DIR / "algorithm_comparison.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Successfully updated latest comparison via direct write.")


# ---------- توابع کمکی CLI ----------
def _resolve_run_dir(arg_dir: Optional[str]) -> Path:
    """مسیر پوشه اجرا را از آرگومان یا با پیدا کردن جدیدترین پوشه تعیین می‌کند."""
    if arg_dir:
        d = Path(arg_dir).resolve()
        if not d.exists():
            raise FileNotFoundError(f"Run directory not found: {d}")
        return d
    
    latest_dirs = [d for d in RESULTS_BASE.iterdir() if d.is_dir()]
    if not latest_dirs:
        raise FileNotFoundError(f"No run directories found in {RESULTS_BASE}")
    
    latest = max(latest_dirs, key=lambda d: d.stat().st_mtime)
    return latest

def parse_arguments() -> argparse.Namespace:
    """پارس کردن آرگومان‌های خط فرمان."""
    parser = argparse.ArgumentParser(description="نتیجه‌کاو اجراها (نمودار/گزارش/به‌روزرسانی latest)")
    parser.add_argument("--run_dir", type=str, default=None, help="مسیر پوشه‌ی اجرای موردنظر")
    return parser.parse_args()


# ---------- اصلی ----------
def main():
    """تابع اصلی ورودی برنامه."""
    try:
        args = parse_arguments()
        run_dir = _resolve_run_dir(args.run_dir)
        logger.info(f"--- Starting analysis for run: {run_dir} ---")

        analyzer = ResultsAnalyzer(run_dir)
        analyzer.load_and_process_data()
        artifacts = analyzer.generate_visualizations()
        analyzer.generate_reports(artifacts)
        analyzer.update_latest_comparison()
        
        logger.info("--- [OK] Analysis completed successfully. ---")

    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Analysis failed: {e}")
    except Exception as e:
        logger.critical(f"An unexpected error occurred: {e}", exc_info=True)

if __name__ == "__main__":
    main()