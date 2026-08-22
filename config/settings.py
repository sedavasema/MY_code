# -*- coding: utf-8 -*-
"""
config/settings.py
تنظیمات یکپارچه پروژه (قابل استفاده در App، الگوریتم‌ها و آزمایش‌ها)

نکته‌ها:
- ساختار این فایل با استفاده از dataclasses بازنویسی شده است تا خوانایی، ایمنی نوعی
  و نگهداری آن بهبود یابد.
- مقادیر پیش‌فرض علمی و امن انتخاب شده‌اند تا با پچ‌های جدید (SLA-aware، Napm-Proxy,
  Network/Migration costs) بدون خطا اجرا شوند.
- می‌توانید با فراخوانی `Settings.override_from_dict(your_json_dict)`، مقادیر را از
  فایل‌های JSON خارجی بارگذاری و روی مقادیر پیش‌فرض بازنویسی کنید.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict # <<< IMPORT asdict
from typing import Any, Dict, List, Optional


@dataclass
class SystemConfig:
    """تنظیمات مربوط به هسته سیستم و سناریوی شبیه‌سازی."""
    pm_count: int = 15
    vm_count: int = 240
    customers: int = 24
    blocks: int = 600
    replication_factor: int = 3

    pm_names: List[str] = field(default_factory=list)
    vm_names: List[str] = field(default_factory=list)
    pm_definitions: List[Dict[str, Any]] = field(default_factory=list)
    vm_template: List[Dict[str, Any]] = field(default_factory=list)
    
    vm_per_customer: Optional[int] = None
    vm_per_customer_list: List[int] = field(default_factory=list)

    energy_model: Dict[str, float] = field(default_factory=lambda: {
        "idle_power": 120.0,
        "max_power": 300.0,
        "efficiency_threshold": 0.6,
        "overload_threshold": 0.9,
    })
    energy_source_mix: Dict[str, float] = field(default_factory=lambda: {
        "coal": 40.0,
        "natural_gas": 30.0,
        "renewable": 30.0,
    })

    def __post_init__(self):
        """اعتبارسنجی اولیه پس از ساخت نمونه."""
        if self.pm_count <= 0 or self.vm_count <= 0 or self.customers <= 0:
            raise ValueError("pm_count, vm_count, and customers must be positive.")


@dataclass
class AlgorithmConfig:
    """تنظیمات مربوط به پارامترهای الگوریتم‌های بهینه‌سازی."""
    nsga2: Dict[str, Any] = field(default_factory=lambda: {
        "population_size": 80,
        "max_generations": 120,
        "napm_phase_ratio": 0.35,
        "napm_topk_ratio": 0.50,
        "napm_random_keep": 2,
        "crossover_rate": 0.9,
        "mutation_rate_vm": 0.10,
        "mutation_rate_vmtype": 0.05,
        "mutation_rate_block": 0.08,
        "random_seed": 2025,
    })
    nsga3: Dict[str, Any] = field(default_factory=lambda: {
        "population_size": 80,
        "max_generations": 120,
        "napm_phase_ratio": 0.35,
        "napm_topk_ratio": 0.50,
        "napm_random_keep": 2,
        "crossover_rate": 0.9,
        "mutation_rate_vm": 0.10,
        "mutation_rate_vmtype": 0.05,
        "mutation_rate_block": 0.08,
        "random_seed": 2025,
        "num_partitions": 12  # این پارامتر جدید برای نقاط مرجع NSGA-III است
    })
    pso: Dict[str, Any] = field(default_factory=lambda: {
        "swarm_size": 60,
        "max_iterations": 120,
        "inertia": 0.4,
        "c1": 2,
        "c2": 2,
        "random_seed": 2025,
        "archive_limit": 100    # حداکثر اندازه آرشیو پارتو
    })
    aco: Dict[str, Any] = field(default_factory=lambda: {
        "ants": 50,
        "max_iterations": 120,  # بهتر است با بقیه الگوریتم‌ها برابر باشد (120)
        "alpha": 1.0,           # وزن فرومون
        "beta": 3.0,           # وزن هیوریستیک
        "rho": 0.5,            # نرخ تبخیر فرومون
        "q": 1.0,             # ضریب فرومون ریخته‌شده
        "random_seed": 2025,
        "archive_limit": 100   # حداکثر اندازه آرشیو پارتو
    })
    hybrid: Dict[str, Any] = field(default_factory=lambda: {
        "enable": True,
        "schedule": "napm->pso->nsga2",
        "max_rounds": 3,
        "random_seed": 2025,
    })


@dataclass
class FitnessConfig:
    """تنظیمات مربوط به وزن‌دهی اهداف و ضرایب برازندگی."""
    weights: Dict[str, float] = field(default_factory=lambda: {
        "profit": 0.35,
        "energy": 0.25,
        "sla": 0.25,
        "innovation": 0.15,
    })

    energy_price: float = 0.08

    # جریمه SLA استاندارد (پچ A)
    sla_overload_threshold: float = 0.90
    sla_migration_time_s: float = 3.0
    sla_expected_mig_per_overload: float = 1.0
    sla_horizon_s: float = 3600.0
    esv_weight: float = 0.20

    # وزن‌های شبکه/مهاجرت (پچ C)
    network_intra_flow: float = 1.0
    network_inter_flow: float = 0.2
    network_cost_weight: float = 0.01
    migration_unit_cost: float = 0.5

    # پارامترهای پایداری/کربن
    carbon_cost_per_kg: float = 0.05


@dataclass
class ExperimentConfig:
    """تنظیمات مربوط به آزمایش‌ها و خروجی‌ها."""
    save_path: str = "experiments/experiment_results"
    save_json: bool = True
    save_plots: bool = True
    plot_convergence: bool = True
    plot_energy: bool = True

    report_metrics: List[str] = field(default_factory=lambda: [
        "profit_total", "energy_cost_total", "total_cost", "sla",
        "carbon_footprint", "resource_efficiency", "load_balancing",
        "sustainability_score", "active_pms",
        "sla_info.slav", "sla_info.esv", "sla_info.otf", "sla_info.pdm"
    ])


@dataclass
class AppConfig:
    """تنظیمات مربوط به رابط کاربری برنامه."""
    title: str = "Cloud VM Placement – Research Edition"
    theme: str = "light"
    language: str = "fa"
    autosave: bool = True


@dataclass
class Settings:
    """
    کلاس اصلی تنظیمات که تمام بخش‌های مختلف را در خود جای داده است.
    این کلاس به شما اجازه می‌دهد تا به صورت ساختاریافته به تنظیمات دسترسی داشته باشید:
    >>> settings.SYSTEM.pm_count
    >>> settings.FITNESS.weights['profit']
    """
    SYSTEM: SystemConfig = field(default_factory=SystemConfig)
    ALGORITHMS: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    FITNESS: FitnessConfig = field(default_factory=FitnessConfig)
    EXPERIMENTS: ExperimentConfig = field(default_factory=ExperimentConfig)
    APP: AppConfig = field(default_factory=AppConfig)

    def override_from_dict(self, external: Dict[str, Any]) -> None:
        """
        مقادیر موجود در این تنظیمات را با یک دیکشنری خارجی (مثلاً از یک فایل JSON)
        بازنویسی می‌کند. این عمل به صورت بازگشتی و با حفظ ساختار dataclass انجام می‌شود.
        """
        if not isinstance(external, dict):
            return

        for section_name, section_data in external.items():
            if not hasattr(self, section_name):
                continue
            
            section_obj = getattr(self, section_name)
            if not isinstance(section_data, dict):
                continue

            for key, value in section_data.items():
                if hasattr(section_obj, key):
                    field_value = getattr(section_obj, key)
                    if hasattr(field_value, 'override_from_dict'):
                        field_value.override_from_dict(value)
                    else:
                        setattr(section_obj, key, value)

    def to_dict(self) -> Dict[str, Any]:
        """تمام تنظیمات را به یک دیکشنری مسطح تبدیل می‌کند."""
        return asdict(self) # <<< USE asdict

# ایجاد یک نمونه سراسری از تنظیمات برای استفاده در کل پروژه
settings = Settings()

# سازگاری با کدهای قدیمی‌تر که ممکن است از S.override_with_json استفاده می‌کردند
def override_with_json(external: Dict[str, Any]) -> None:
    """یک تابع wrapper برای سازگاری با نسخه‌های قبلی."""
    settings.override_from_dict(external)