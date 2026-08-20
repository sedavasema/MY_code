# -*- coding: utf-8 -*-
"""
core/system.py
مدل سیستم + نام‌گذاری Rack-aware + انرژی واقع‌گرایانه.
این فایل یک دیجیتال توین دقیق از یک مرکز داده را تعریف می‌کند.

تغییرات کلیدی در این نسخه:
- کلاس `System` به `CustomerTierResolver` تغییر نام یافت تا از تداخل با `SystemModel` جلوگیری شود.
- متد `from_cfg` به متدهای کمکی کوچک‌تر شکسته شد تا خوانایی افزایش یابد.
- متدها با docstring‌های دقیق مستندسازی شدند.
- کد با کامنت‌ها به بخش‌های منطقی تقسیم‌بندی شد.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import json
import os 
import random
import re
import string
import logging

log = logging.getLogger(__name__)

# ----------------- داده‌های پیش‌فرض -----------------
# نکته: کلید "storage" (بر حسب GB) ظرفیت ذخیره‌سازی فیزیکی هر PM است.
# این بُعد قبلاً در مدل وجود نداشت و برای پشتیبانی از replica placement اضافه شده است
# (نگاه کنید به بحث «افزودن storageCap» در طراحی مدل).
_PM_MODELS: List[Dict[str, Any]] = [
    {"model": "Dell R740",        "cpu": 64, "io": 70, "net": 80, "storage": 40000, "energyIdle": 100, "energyMax": 300, "minfailrate": 0.002, "capacity": 10},
    {"model": "Dell R640",        "cpu": 48, "io": 65, "net": 75, "storage": 32000, "energyIdle": 95,  "energyMax": 280, "minfailrate": 0.003, "capacity": 8},
    {"model": "HPE DL380",        "cpu": 56, "io": 60, "net": 70, "storage": 36000, "energyIdle": 90,  "energyMax": 260, "minfailrate": 0.0025, "capacity": 9},
    {"model": "HPE DL360",        "cpu": 40, "io": 55, "net": 65, "storage": 28000, "energyIdle": 85,  "energyMax": 240, "minfailrate": 0.003, "capacity": 7},
    {"model": "Lenovo SR650",     "cpu": 72, "io": 80, "net": 85, "storage": 48000, "energyIdle": 110, "energyMax": 310, "minfailrate": 0.0015, "capacity": 12},
    {"model": "Cisco C220",       "cpu": 48, "io": 60, "net": 75, "storage": 32000, "energyIdle": 100, "energyMax": 290, "minfailrate": 0.002, "capacity": 8},
    {"model": "Fujitsu RX2540",   "cpu": 64, "io": 70, "net": 80, "storage": 40000, "energyIdle": 95,  "energyMax": 280, "minfailrate": 0.0022, "capacity": 10},
    {"model": "Supermicro 1029U", "cpu": 56, "io": 65, "net": 78, "storage": 36000, "energyIdle": 92,  "energyMax": 275, "minfailrate": 0.002, "capacity": 9},
    {"model": "Huawei Pro",       "cpu": 60, "io": 68, "net": 82, "storage": 40000, "energyIdle": 105, "energyMax": 295, "minfailrate": 0.0021, "capacity": 10},
    {"model": "Inspur NF5280",    "cpu": 64, "io": 72, "net": 85, "storage": 44000, "energyIdle": 98,  "energyMax": 300, "minfailrate": 0.0018, "capacity": 11},
    {"model": "Oracle X8-2L",     "cpu": 48, "io": 66, "net": 76, "storage": 32000, "energyIdle": 97,  "energyMax": 285, "minfailrate": 0.0024, "capacity": 8},
    {"model": "Tyan HX",          "cpu": 52, "io": 62, "net": 73, "storage": 32000, "energyIdle": 96,  "energyMax": 278, "minfailrate": 0.0023, "capacity": 8},
]

# نکته: کلید "storage" (بر حسب GB) ظرفیت ذخیره‌سازی هر VM template است — این بُعد
# قبلاً وجود نداشت و برای محدودکردن جایابی replica (constraint C3) اضافه شده.
_VM_TEMPLATES: List[Dict[str, Any]] = [
    {"type": "t3.micro", "cpu": 2, "io": 5,  "net": 5,  "storage": 40,  "cost": 5000}, {"type": "t3.small", "cpu": 2, "io": 10, "net": 10, "storage": 60,  "cost": 7000},
    {"type": "t3.medium","cpu": 2, "io": 15, "net": 15, "storage": 80,  "cost": 9000}, {"type": "t3.large", "cpu": 2, "io": 20, "net": 20, "storage": 100, "cost": 11000},
    {"type": "t3.xlarge","cpu": 4, "io": 25, "net": 25, "storage": 160, "cost": 15000}, {"type": "m5.large", "cpu": 4, "io": 30, "net": 30, "storage": 200, "cost": 20000},
    {"type": "m5.xlarge","cpu": 8, "io": 35, "net": 35, "storage": 320, "cost": 25000}, {"type": "m5.2xlarge", "cpu": 8, "io": 40, "net": 40, "storage": 400, "cost": 30000},
    {"type": "c5.large", "cpu": 4, "io": 28, "net": 30, "storage": 210, "cost": 21000}, {"type": "c5.xlarge", "cpu": 8, "io": 38, "net": 40, "storage": 340, "cost": 27000},
    {"type": "c5.2xlarge", "cpu": 8, "io": 45, "net": 50, "storage": 450, "cost": 35000}, {"type": "r5.large", "cpu": 4, "io": 32, "net": 30, "storage": 220, "cost": 22000},
    {"type": "r5.xlarge", "cpu": 8, "io": 40, "net": 35, "storage": 360, "cost": 28000}, {"type": "r5.2xlarge", "cpu": 8, "io": 50, "net": 50, "storage": 480, "cost": 37000},
    {"type": "n2-standard-2","cpu": 8,  "io": 40, "net": 40, "storage": 340, "cost": 34000}, {"type": "n2-standard-4","cpu": 16, "io": 60, "net": 60, "storage": 640, "cost": 50000},
    {"type": "e2-standard-2","cpu": 4,  "io": 20, "net": 20, "storage": 150, "cost": 12000}, {"type": "e2-standard-4","cpu": 8,  "io": 40, "net": 40, "storage": 320, "cost": 25000},
    {"type": "Standard_D2s_v3","cpu": 2, "io": 20, "net": 25, "storage": 160, "cost": 15000}, {"type": "Standard_D4s_v3","cpu": 4, "io": 40, "net": 40, "storage": 300, "cost": 28000},
    {"type": "Standard_F2s_v2","cpu": 2, "io": 25, "net": 30, "storage": 170, "cost": 16000}, {"type": "Standard_F4s_v2","cpu": 4, "io": 35, "net": 45, "storage": 280, "cost": 24000},
    {"type": "Standard_E2s_v3","cpu": 2, "io": 30, "net": 30, "storage": 180, "cost": 17000}, {"type": "Standard_E4s_v3","cpu": 4, "io": 40, "net": 50, "storage": 290, "cost": 26000},
    {"type": "a2-highgpu-1g","cpu": 12,"io": 50, "net": 60, "storage": 500, "cost": 80000},
]

# ----------------- تابع مشترک محاسبه‌ی minVM(c) -----------------
def compute_min_vm(size_gb: float, replication_factor: int, max_vm_storage_cap: float) -> int:
    """
    پیاده‌سازی مرجع فرمول minVM(c) — هم در SystemModel و هم در
    CustomerTierResolver استفاده می‌شود تا منطق در دو جا تکرار نشود.

        StorageNeeded(c) = Size(c) × fR_tier(c)
        minVM(c) = ceil( StorageNeeded(c) / max_t(storageCap_t) )
    """
    storage_needed = float(size_gb) * int(replication_factor)
    if max_vm_storage_cap <= 0:
        return 1
    import math
    return max(1, math.ceil(storage_needed / max_vm_storage_cap))


# ----------------- توابع کمکی نام‌گذاری -----------------
def _rack_letter(idx_zero_based: int, per_rack: int = 4) -> str:
    return string.ascii_uppercase[idx_zero_based // per_rack]

def _pm_real_name_from_index(idx_zero_based: int) -> str:
    model = _PM_MODELS[idx_zero_based % len(_PM_MODELS)]["model"]
    rack = _rack_letter(idx_zero_based)
    return f"Rack{rack}-{model} #{idx_zero_based+1:02d}"

_PM_KEY_RE = re.compile(r"Rack([A-Z])\-PM\-(\d+)$")
_VM_KEY_RE = re.compile(r"^(?:CUST\-)?VM\-(\d+)$")
_VM_DIGIT_RE = re.compile(r"^\d+$")

def _build_vm_display_map(vm_count: int, vm_per_customer_list: Optional[List[int]]) -> Dict[str, str]:
    display_map: Dict[str, str] = {}
    if vm_count <= 0: return display_map
    if not vm_per_customer_list:
        for i in range(1, vm_count + 1):
            label = f"VM-{i:03d}"
            key_std = f"{i - 1}"
            display_map[f"CUST-VM-{key_std}"] = label
            display_map[f"VM-{key_std}"] = label
            display_map[str(i - 1)] = label
        return display_map

    cust_idx = 1
    remain = vm_per_customer_list[0]
    for i in range(1, vm_count + 1):
        if remain == 0 and cust_idx < len(vm_per_customer_list):
            cust_idx += 1
            remain = vm_per_customer_list[cust_idx - 1]
        order_in_cust = (vm_per_customer_list[cust_idx - 1] - remain + 1) if remain > 0 else 1
        label = f"Cust{cust_idx:02d}-VM{order_in_cust:02d}"
        key_std = f"{i - 1}"
        display_map[f"CUST-VM-{key_std}"] = label
        display_map[f"VM-{key_std}"] = label
        display_map[str(key_std)] = label
        remain = max(0, remain - 1)
    return display_map

# ----------------- کلاس اصلی مدل سیستم -----------------
@dataclass
class SystemModel:
    """
    یک مدل جامع و دقیق از یک مرکز داده مجازی.
    این کلاس شامل ابعاد سیستم، تعاریف سخت‌افزاری، قوانین نام‌گذاری،
    مدل‌های انرژی و شبکه و توابع کمکی برای محاسبات مختلف است.
    """
    # --- ابعاد اصلی سیستم ---
    pm_count: int
    vm_count: int
    customers: int
    generations: int
    population_size: int
    blocks: int
    replication_factor: int

    # --- نام‌گذاری و نمایش ---
    pm_names: List[str] = field(default_factory=list)
    vm_names: List[str] = field(default_factory=list)
    pmDefinition: List[Dict[str, Any]] = field(default_factory=list)
    vmTemplate: List[Dict[str, Any]] = field(default_factory=list)
    vm_per_customer: int = 0
    vm_per_customer_list: List[int] = field(default_factory=list)
    pm_names_real: List[str] = field(default_factory=list)
    vm_display_map: Dict[str, str] = field(default_factory=dict)

    # --- وضعیت پویا (برای UI/نمایش) ---
    _cached_pm_status: List[Dict[str, Any]] = field(default_factory=list, repr=False)
    _cached_vm_status: List[Dict[str, Any]] = field(default_factory=list, repr=False)
    _status_ready: bool = field(default=False, repr=False)

    # --- ثابت‌های اقتصادی و SLA ---
    ENERGY_PRICE: float = 0.08
    SLA_PENALTY_RATE: float = 500.0
    BUDGET_PENALTY_WEIGHT: float = 0.5
    FITNESS_SLA_MULTIPLIER: float = 10.0
    VM_COST_RATIO: float = 0.7

    # --- سطوح مشتری/SLA ---
    # نکته: "replication_factor" اینجا اضافه شده — طبق فرمول‌بندی توافق‌شده،
    # فاکتور تکرار دیگر یک پارامتر آزاد نیست، بلکه از سطح SLA مشتری مشتق می‌شود.
    customer_tiers: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "gold":   {"min_uptime": 99.9, "max_latency": 50,  "price_multiplier": 2.0, "vm_type": "high_performance", "replication_factor": 3},
        "silver": {"min_uptime": 99.5, "max_latency": 100, "price_multiplier": 1.5, "vm_type": "standard",         "replication_factor": 2},
        "bronze": {"min_uptime": 99.0, "max_latency": 200, "price_multiplier": 1.0, "vm_type": "basic",            "replication_factor": 1},
    })

    vm_tiers: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "high_performance": {"cpu": 8, "memory": 32, "storage": 500, "cost_multiplier": 2.0},
        "standard":         {"cpu": 4, "memory": 16, "storage": 250, "cost_multiplier": 1.5},
        "basic":            {"cpu": 2, "memory": 8,  "storage": 100, "cost_multiplier": 1.0},
    })

    # --- مدل‌های انرژی و شبکه ---
    energy_model: Dict[str, float] = field(default_factory=lambda: {
        "idle_power": 120.0, "max_power": 300.0,
        "efficiency_threshold": 0.6, "overload_threshold": 0.9
    })
    energy_source_mix: Dict[str, float] = field(default_factory=lambda: {'coal': 40, 'natural_gas': 30, 'renewable': 30})
    RACK_SIZE: int = 4
    RACKS_PER_POD: int = 8

    # =================== متدهای کارخانه (Factory Methods) ===================
    @classmethod
    def from_cfg(cls, cfg: Dict[str, Any]) -> "SystemModel":
        """
        یک نمونه SystemModel از یک دیکشنری کانفیگ می‌سازد.
        این متد به صورت داخلی از متدهای کمکی برای خوانایی بیشتر استفاده می‌کند.
        """
        return cls(
            pm_count=cfg.get("pm_count", 0),
            vm_count=cfg.get("vm_count", 0),
            customers=cfg.get("customers", 0),
            generations=cfg.get("generations", 0),
            population_size=cfg.get("population_size", 0),
            blocks=cfg.get("blocks", 0),
            replication_factor=cfg.get("replication_factor", 3),
            pm_names=cls._init_pm_names(cfg),
            vm_names=cls._init_vm_names(cfg),
            pmDefinition=cls._init_pm_definitions(cfg),
            vmTemplate=cls._init_vm_templates(cfg),
            vm_per_customer=cls._init_vm_per_customer(cfg),
            vm_per_customer_list=cls._init_vm_per_customer_list(cfg),
            pm_names_real=cls._init_pm_names_real(cfg),
            vm_display_map=cls._init_vm_display_map(cfg),
            energy_source_mix=cfg.get("energy_source_mix", {}),
        )

    @staticmethod
    def _init_pm_names(cfg: Dict[str, Any]) -> List[str]:
        return list(cfg.get("pm_names") or [f"PM-{i+1:02d}" for i in range(cfg.get("pm_count", 0))])

    @staticmethod
    def _init_vm_names(cfg: Dict[str, Any]) -> List[str]:
        return list(cfg.get("vm_names") or [f"VM-{i+1:03d}" for i in range(cfg.get("vm_count", 0))])

    @staticmethod
    def _init_pm_definitions(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        pm_count = cfg.get("pm_count", 0)
        pm_defs = list(cfg.get("pm_definitions") or [])
        if not pm_defs and pm_count > 0:
            k = len(_PM_MODELS) or 1
            pm_defs = [dict(_PM_MODELS[i % k]) for i in range(pm_count)]
        return pm_defs

    @staticmethod
    def _init_vm_templates(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(cfg.get("vm_template") or _VM_TEMPLATES)

    @staticmethod
    def _init_vm_per_customer(cfg: Dict[str, Any]) -> int:
        vm_count = cfg.get("vm_count", 0)
        customers = cfg.get("customers", 0)
        vpc = cfg.get("vm_per_customer")
        if vpc is None:
            vpc = max(1, (vm_count // max(1, customers)) if customers else 2)
        return int(vpc)

    @staticmethod
    def _init_vm_per_customer_list(cfg: Dict[str, Any]) -> List[int]:
        vm_count = cfg.get("vm_count", 0)
        customers = cfg.get("customers", 0)
        vm_list = list(cfg.get("vm_per_customer_list") or [])
        if not vm_list and customers and vm_count:
            base = vm_count // customers
            rem = vm_count % customers
            vm_list = [base + (1 if i < rem else 0) for i in range(customers)]
        return vm_list

    @staticmethod
    def _init_pm_names_real(cfg: Dict[str, Any]) -> List[str]:
        pm_count = cfg.get("pm_count", 0)
        return list(cfg.get("pm_names_real") or [_pm_real_name_from_index(i) for i in range(pm_count)])

    @staticmethod
    def _init_vm_display_map(cfg: Dict[str, Any]) -> Dict[str, str]:
        vm_count = cfg.get("vm_count", 0)
        vm_list = cfg.get("vm_per_customer_list")
        return _build_vm_display_map(vm_count, vm_list)

    # =================== متدهای کمکی نام‌گذاری و نمایش ===================
    def pm_display(self, key: Any) -> str:
        """یک کلید (ایندکس یا رشته) را به نام نمایشی PM تبدیل می‌کند."""
        if isinstance(key, int):
            idx = max(0, min(self.pm_count - 1, key))
            return self.pm_names_real[idx] if 0 <= idx < len(self.pm_names_real) else _pm_real_name_from_index(idx)
        s = str(key)
        m = _PM_KEY_RE.match(s)
        if m:
            try:
                n = int(m.group(2)) - 1
                return self.pm_names_real[n] if 0 <= n < len(self.pm_names_real) else _pm_real_name_from_index(max(0, n))
            except Exception: pass
        if s.isdigit():
            return self.pm_display(int(s))
        if s in self.pm_names_real:
            return s
        return s

    def vm_display(self, key: Any) -> str:
        """یک کلید (ایندکس یا رشته) را به نام نمایشی VM تبدیل می‌کند."""
        s = str(key)
        if s in self.vm_display_map:
            return self.vm_display_map[s]
        if _VM_DIGIT_RE.match(s):
            num = int(s) + 1
            return self.vm_display_map.get(str(num - 1), self.vm_display_map.get(f"VM-{num:03d}", f"VM-{num:03d}"))
        m = _VM_KEY_RE.match(s)
        if m:
            num = int(m.group(1))
            return self.vm_display_map.get(f"CUST-VM-{num:03d}", self.vm_display_map.get(f"VM-{num:03d}", f"VM-{num:03d}"))
        return s

    def pm_names_by_rack(self, per_rack: int = 4) -> Dict[str, List[str]]:
        """نام PMها را بر اساس رک گروه‌بندی می‌کند."""
        out: Dict[str, List[str]] = {}
        for i in range(self.pm_count):
            rack = _rack_letter(i, per_rack)
            out.setdefault(f"Rack{rack}", []).append(self.pm_display(i))
        return out

    # =================== متدهای SLA و سطوح مشتری ===================
    def get_customer_tier(self, customer_idx: int) -> str:
        """سطح مشتری (gold/silver/bronze) را بر اساس اندیس برمی‌گرداند."""
        if customer_idx < self.customers * 0.3: return "gold"
        if customer_idx < self.customers * 0.8: return "silver"
        return "bronze"

    def get_vm_type_for_customer(self, customer_idx: int) -> str:
        """نوع VM پیشنهادی برای یک مشتری را برمی‌گرداند."""
        return self.customer_tiers[self.get_customer_tier(customer_idx)]["vm_type"]

    def get_replication_factor_for_tier(self, tier: str) -> int:
        """
        فاکتور تکرار (replication factor) مشتق‌شده از سطح SLA.
        طبق فرمول‌بندی توافق‌شده: fR_tier(c) دیگر پارامتر آزاد نیست.
        """
        return int(self.customer_tiers.get(tier, {}).get("replication_factor", 1))

    def max_vm_storage_capacity(self) -> float:
        """
        بزرگ‌ترین ظرفیت ذخیره‌سازی در میان تمام VM template های موجود.
        برای محاسبه‌ی کران پایین minVM(c) استفاده می‌شود (بدترین‌حالت خوش‌بینانه).
        """
        if not self.vmTemplate:
            return 1.0
        return max(float(t.get("storage", 1.0)) for t in self.vmTemplate)

    def min_vm_for_customer(self, size_gb: float, tier: str) -> int:
        """
        کران پایین تعداد VM (DataNode) لازم برای سرویس‌دهی به یک مشتری.

        فرمول (طبق طراحی رسمی مسئله):
            StorageNeeded(c) = Size(c) × fR_tier(c)
            minVM(c) = ceil( StorageNeeded(c) / max_t(storageCap_t) )

        این فقط یک کران پایینِ شدنی‌بودن است؛ تعداد واقعی VM (که می‌تواند
        بیشتر باشد، بسته به انتخاب vmtype توسط الگوریتم) بخشی از فضای
        جستجوی بهینه‌سازی باقی می‌ماند.
        """
        fR = self.get_replication_factor_for_tier(tier)
        return compute_min_vm(size_gb, fR, self.max_vm_storage_capacity())

    # =================== متدهای محاسباتی (انرژی و شبکه) ===================
    def calculate_pm_power(self, pm_idx: int, utilization: float) -> float:
        """
        توان مصرفی یک PM را بر اساس میزان استفاده آن محاسبه می‌کند.
        این مدل یک منحنی غیرخطی و واقع‌گرایانه را شبیه‌سازی می‌کند.
        """
        if 0 <= pm_idx < len(self.pmDefinition):
            pm_spec = self.pmDefinition[pm_idx]
            idle = float(pm_spec.get("energyIdle", 100.0))
            maxp = float(pm_spec.get("energyMax", 300.0))
        else:
            idle, maxp = 100.0, 300.0
        
        if utilization <= 0: return idle * 0.5
        if utilization <= 0.1: return idle * 0.5 + (idle * 0.5) * (utilization / 0.1)
        if utilization <= 0.6:
            norm = (utilization - 0.1) / 0.5
            return idle + (maxp - idle) * 0.4 * (norm ** 1.2)
        if utilization <= 0.9:
            norm = (utilization - 0.6) / 0.3
            return idle + (maxp - idle) * (0.4 + 0.4 * (norm ** 1.5))
        
        overload = (utilization - 0.9) * 200.0
        return maxp + overload

    def rack_index(self, pm_idx: int) -> int:
        """اندیس رک یک PM را برمی‌گرداند."""
        return int(pm_idx) // int(self.RACK_SIZE)

    def pod_index(self, pm_idx: int) -> int:
        """اندیس پاد (Pod) یک PM را برمی‌گرداند."""
        return self.rack_index(pm_idx) // int(self.RACKS_PER_POD)

    def network_distance(self, pm_a: int, pm_b: int) -> int:
        """
        تعداد هاپ تقریبی بین دو PM را بر اساس توپولوژی شبکه برمی‌گرداند.
        این مدل یک توپولوژی ساده‌شده از مرکز داده را شبیه‌سازی می‌کند.
        """
        if pm_a == pm_b: return 0
        ra, rb = self.rack_index(pm_a), self.rack_index(pm_b)
        if ra == rb: return 2
        pa, pb = self.pod_index(pm_a), self.pod_index(pm_b)
        return 4 if pa == pb else 6

    # =================== متدهای وضعیت نمایشی (برای UI) ===================
    def initialize_resource_status(self) -> None:
        """
        وضعیت اولیه و تصادفی منابع را برای نمایش در UI تولید می‌کند.
        این بخش صرفاً برای اهداف نمایشی است و در محاسبات اصلی استفاده نمی‌شود.
        """
        self._cached_pm_status = []
        self._cached_vm_status = []
        half = max(1, self.pm_count // 2)
        for i, pm in enumerate(self.pmDefinition):
            active = (i < half)
            idle = float(pm.get("energyIdle", 90))
            peak = float(pm.get("energyMax", 260))
            info = {
                "id": i, "model": pm.get("model", self.pm_display(i)),
                "status": "روشن" if active else "خاموش",
                "power_usage": round(idle + (peak - idle) * 0.3, 2) if active else 0.0,
                "cpu_load": random.randint(40, 80) if active else 0,
                "mem_load": random.randint(30, 70) if active else 0,
                "io_load":  random.randint(20, 60) if active else 0,
                "net_load": random.randint(10, 50) if active else 0,
                "allocated_vms": [],
            }
            self._cached_pm_status.append(info)
        
        active_pms = [pm for pm in self._cached_pm_status if pm["status"] == "روشن"] or [self._cached_pm_status[0]]
        for cust_idx in range(self.customers):
            host = random.choice(active_pms)["id"]
            vm_name = f"VM-{host}-{len(self._cached_pm_status[host]['allocated_vms'])+1}"
            self._cached_pm_status[host]["allocated_vms"].append(vm_name)
            tpl = random.choice(self.vmTemplate)
            self._cached_vm_status.append({
                "id": vm_name, "customer_idx": cust_idx, "customer_name": f"مشتری {cust_idx+1:02d}",
                "profile": "T3", "budget": 0.0, "blocks": 500,
                "vm_type": tpl.get("type", "t3.small"), "vm_cost": float(tpl.get("cost", 10000)),
                "host_pm": host
            })
        self._status_ready = True

    def get_realtime_status(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """وضعیت تولید شده برای نمایش در UI را برمی‌گرداند."""
        if not self._status_ready:
            self.initialize_resource_status()
        return self._cached_pm_status, self._cached_vm_status

    # =================== متدهای کمکی نهایی ===================
    def to_snapshot(self) -> Dict[str, Any]:
        """یک اسنپ‌شات (snapshot) از وضعیت فعلی مدل برمی‌گرداند."""
        return {
            "pm_count": self.pm_count, "vm_count": self.vm_count, "customers": self.customers,
            "generations": self.generations, "population_size": self.population_size,
            "blocks": self.blocks, "replication_factor": self.replication_factor,
            "pm_names": self.pm_names, "vm_names": self.vm_names,
            "pm_definitions": self.pmDefinition, "vm_template": self.vmTemplate,
            "vm_per_customer": self.vm_per_customer, "vm_per_customer_list": self.vm_per_customer_list,
            "pm_names_real": self.pm_names_real, "vm_display_map": self.vm_display_map,
        }

def create_system_model(cfg: Dict[str, Any]) -> SystemModel:
    """تابع کارخانه برای ساخت SystemModel از کانفیگ."""
    return SystemModel.from_cfg(cfg)

# ----------------- کلاس کمکی برای سطوح مشتری -----------------
# نکته: این کلاس در fitness_calculator.py نیز استفاده می‌شود.
# نام آن از System به CustomerTierResolver تغییر یافت تا از تداخل جلوگیری شود.
class CustomerTierResolver:
    """
    این کلاس برای تعیین سطح مشتری بر اساس داده‌های ورودی (مانند customers.json) استفاده می‌شود.
    این کلاس در fitness_calculator.py نمونه‌سازی و استفاده می‌شود.
    """
    # مقدار پیش‌فرض حجم داده وقتی customers.json فیلد size_gb ندارد
    # (فقط برای سازگاری با داده‌های قدیمی؛ باید در customers.json واقعی همیشه ست شود)
    _DEFAULT_SIZE_GB = 100.0

    def __init__(self, config):
        self.config = config
        self.vm_per_customer = int(config.get("vm_per_customer", 3))
        self.customer_tiers = config.get("customer_tiers", {
            "gold":   {"price_multiplier": 1.4, "replication_factor": 3},
            "silver": {"price_multiplier": 1.2, "replication_factor": 2},
            "bronze": {"price_multiplier": 1.0, "replication_factor": 1},
        })
        # برای محاسبه‌ی minVM(c) به max ظرفیت ذخیره‌سازی VM templateها نیاز داریم
        self._vm_template = list(config.get("vmTemplate") or config.get("vm_template") or _VM_TEMPLATES)
        self._customers = self._load_customers()
        self._priority_to_tier = {"high": "gold", "medium": "silver", "low": "bronze"}
        self._profile_to_tier  = {"large": "gold", "medium": "silver", "small": "bronze"}

    def _load_customers(self) -> List[Dict[str, Any]]:
        """مشتریان را از فایل data/customers.json می‌خواند."""
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        cust_path = os.path.join(data_dir, "customers.json")
        if os.path.exists(cust_path):
            with open(cust_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else data.get("customers", [])
        return []

    def get_customer_tier(self, customer_id: int) -> str:
        """سطح مشتری را بر اساس شناسه آن برمی‌گرداند."""
        if not self._customers: return "bronze"
        i = max(0, min(customer_id, len(self._customers) - 1))
        row = self._customers[i]
        tier = self._priority_to_tier.get(str(row.get("priority","")).lower())
        if not tier:
            tier = self._profile_to_tier.get(str(row.get("profile","")).lower(), "bronze")
        return tier

    def get_customer_size_gb(self, customer_id: int) -> float:
        """
        حجم داده‌ی درخواستی مشتری (Size(c)) را برمی‌گرداند.
        این تنها ورودی مستقیم مشتری (به‌همراه tier) طبق مدل درخواست توافق‌شده است.
        """
        if not self._customers:
            return self._DEFAULT_SIZE_GB
        i = max(0, min(customer_id, len(self._customers) - 1))
        row = self._customers[i]
        return float(row.get("size_gb", row.get("data_size_gb", self._DEFAULT_SIZE_GB)))

    def get_replication_factor_for_tier(self, tier: str) -> int:
        """فاکتور تکرار مشتق‌شده از سطح SLA (fR_tier)."""
        return int(self.customer_tiers.get(tier, {}).get("replication_factor", 1))

    def _max_vm_storage_capacity(self) -> float:
        if not self._vm_template:
            return 1.0
        return max(float(t.get("storage", 1.0)) for t in self._vm_template)

    def min_vm_for_customer(self, customer_id: int) -> int:
        """
        کران پایین تعداد VM لازم برای یک مشتری خاص — پیاده‌سازی همان
        فرمول minVM(c) که در SystemModel هم موجود است (از تابع مشترک
        compute_min_vm استفاده می‌کند تا منطق تکرار نشود).
        """
        size_gb = self.get_customer_size_gb(customer_id)
        tier = self.get_customer_tier(customer_id)
        fR = self.get_replication_factor_for_tier(tier)
        return compute_min_vm(size_gb, fR, self._max_vm_storage_capacity())