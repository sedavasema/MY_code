# -*- coding: utf-8 -*-
"""
fitness_calculator.py
محاسبه‌ی بردار اهداف چندگانه (۴ هدف نهایی) برای NSGA-II.

نکته‌ی مهم نسبت به نسخه‌ی قبلی: این ماژول دیگر یک اسکالر ترکیبی وزن‌دهی‌شده
('fitness') تولید نمی‌کند، چون این کار عملاً NSGA-II را به یک weighted-sum GA
تبدیل می‌کرد و منطق Pareto-based را دور می‌زد. در عوض، دقیقاً ۴ هدف مستقل
برمی‌گرداند که NSGA-II (در nsga2_optimizer.py) باید مستقیماً روی بردار آن‌ها
dominance و crowding distance را محاسبه کند:

    max F1 = Profit
    min F2 = Energy
    min F3 = SLAV
    min F4 = Unavailability

--------------------------------------------------------------------------
قرارداد ساختار کروموزوم (chromosome contract) — نسخه‌ی جدید:

    chromosome = {
        'vm_customer':  [c_0, c_1, ...],   # شناسه‌ی مشتری هر VM (به‌جای تقسیم صحیح ثابت)
        'vm':           [pm_0, pm_1, ...], # allocation: PM میزبان هر VM
        'vmtype':       [t_0, t_1, ...],   # vmtype: نوع/template هر VM
        'block_customer': [c_0, c_1, ...], # شناسه‌ی مشتری هر replica
        'block_chunk':  [x_0, x_1, ...],   # شناسه‌ی chunk هر replica (برای گروه‌بندی replica های یک chunk)
        'block':        [vmIdx_0, ...],    # placement: VM میزبان هر replica (اندیس در آرایه‌ی 'vm')
        '_prev_vm_host': [...]  (اختیاری، برای هزینه‌ی migration)
    }

این تغییر لازم بود چون با minVM(c) متغیر (نه vm_per_customer ثابت)، دیگر
نمی‌توان شناسه‌ی مشتری هر VM را از طریق تقسیم صحیح ایندکس به‌دست آورد.
"""

from __future__ import annotations
import random
import math
import numpy as np
import warnings
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

# SLA metrics (نسخه‌ی استاندارد شده)
from utils.sla_metrics import compute_otf_pdm_slav_esv
from core.system import CustomerTierResolver

# =================== ثابت‌های جهانی ===================
DEFAULT_ENERGY_SOURCE_MIX: Dict[str, float] = {'coal': 40, 'natural_gas': 30, 'renewable': 30}
MIGRATION_UNIT_COST: float = 0.5
FAILURE_HORIZON_WEEKS: float = 1.0


# =================== کلاس‌های کمکی (فقط برای گزارش/تشخیص، نه هدف) ===================
class SustainabilityMetrics:
    """معیارهای پایداری — فقط برای گزارش تشخیصی، NOT بخشی از بردار اهداف."""
    _CARBON_FACTORS = {
        "coal": 0.98, "natural_gas": 0.49, "nuclear": 0.015, "hydro": 0.024,
        "solar": 0.048, "wind": 0.011, "other": 0.5, "renewable": 0.03
    }

    @classmethod
    def calculate_carbon_footprint(cls, energy_consumption: float, energy_source_mix: Dict[str, float]) -> float:
        total = 0.0
        for src, pct in (energy_source_mix or {}).items():
            factor = cls._CARBON_FACTORS.get(src, 0.5)
            total += energy_consumption * (float(pct) / 100.0) * factor
        return float(total)


class UnavailabilityMetrics:
    """
    محاسبه‌ی File Unavailability — طبق فرمول‌بندی مقاله‌ی پایه (Guerrero et al. 2018،
    Eq.16-17)، که در نسخه‌ی قبلی کد کاملاً غایب بود.

        Unavailability(c) = Sum_x BlockUnavailability(x)
        BlockUnavailability(x) = Prod_{pm in PM(x)} ( pmFail_pm + Prod_{vm in A} vmFail_vm )

    که PM(x) مجموعه‌ی PM های میزبانِ حداقل یک replica از chunk x است، و A
    مجموعه‌ی VMهایی روی همان PM که replica ای از همان chunk را نگه می‌دارند.
    """

    @staticmethod
    def _avg_fail_rate(entry: Dict[str, Any]) -> float:
        lo = float(entry.get("minfailrate", 0.0))
        hi = float(entry.get("maxfailrate", lo))
        return (lo + hi) / 2.0

    @classmethod
    def calculate(cls, system: Any, block_customer: List[int], block_chunk: List[int],
                  block_vm: List[int], vm_allocation: List[int]) -> float:
        pm_defs = getattr(system, "pmDefinition", [])
        vm_defs = getattr(system, "vmDefinition", None) or getattr(system, "vmTemplate", [])

        chunks: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i in range(len(block_vm)):
            key = (block_customer[i] if i < len(block_customer) else 0,
                   block_chunk[i] if i < len(block_chunk) else 0)
            chunks[key].append(block_vm[i])

        total_unavailability = 0.0
        for (_, _), vm_indices in chunks.items():
            pm_of_replica: Dict[int, int] = {}
            for vm_idx in vm_indices:
                if 0 <= vm_idx < len(vm_allocation):
                    pm_of_replica[vm_idx] = vm_allocation[vm_idx]

            pm_to_vms: Dict[int, List[int]] = defaultdict(list)
            for vm_idx, pm_idx in pm_of_replica.items():
                pm_to_vms[pm_idx].append(vm_idx)

            if not pm_to_vms:
                continue

            block_unavail = 1.0
            for pm_idx, vm_list in pm_to_vms.items():
                pm_fail = cls._avg_fail_rate(pm_defs[pm_idx]) if 0 <= pm_idx < len(pm_defs) else 0.5
                vm_fail_product = 1.0
                for vm_idx in vm_list:
                    vfail = 0.1
                    if isinstance(vm_defs, list) and vm_idx < len(vm_defs):
                        vfail = cls._avg_fail_rate(vm_defs[vm_idx])
                    vm_fail_product *= vfail
                block_unavail *= (pm_fail + vm_fail_product)

            total_unavailability += block_unavail

        return float(total_unavailability)


# =================== کلاس اصلی محاسبه‌ی اهداف ===================
class FitnessCalculator:
    """
    کلاس اصلی برای محاسبه‌ی بردار ۴هدفه‌ی یک راه‌حل (کروموزوم).
    خروجی مستقیماً برای NSGA-II (Pareto dominance) استفاده می‌شود، نه یک اسکالر ترکیبی.
    """
    def __init__(self, system: Any, energy_source_mix: Optional[Dict[str, float]] = None):
        self.system = system
        self.energy_source_mix = energy_source_mix or DEFAULT_ENERGY_SOURCE_MIX
        self._customer_resolver = CustomerTierResolver(system.__dict__) if hasattr(system, '__dict__') else None

    def _calculate_profit(self, vm_customer: List[int], vm_allocation: List[int], vm_type_allocation: List[int]) -> float:
        """
        محاسبه‌ی سود — نسخه‌ی اصلاح‌شده.

        نکته‌ی مهم نسبت به نسخه‌ی قبلی: درآمد دیگر به‌ازای هر VM محاسبه نمی‌شود
        (که باعث می‌شد افزودن VM بی‌رویه همیشه سود را افزایش دهد و نمودار
        همگرایی هرگز به اشباع نرسد). درآمد یک‌بار به‌ازای هر مشتری، متناسب با
        حجم داده‌ی درخواستی‌اش (Size(c))، محاسبه می‌شود — دقیقاً مثل دنیای واقعی
        که مشتری برای ظرفیت داده پرداخت می‌کند، نه برای تعداد VM ای که provider
        داخلاً برای سرویس‌دهی انتخاب می‌کند. هزینه (VM cost) هنوز به‌ازای هر VM
        جمع می‌شود؛ این عدم‌تقارن، یک trade-off اقتصادی واقعی ایجاد می‌کند:
        VM اضافه = فقط هزینه، مگر اینکه در اهداف دیگر (انرژی/SLAV/Unavailability)
        سودمند باشد.
        """
        if not self._customer_resolver:
            return 0.0
        vm_template = getattr(self.system, "vmTemplate", [])

        # --- درآمد: یک‌بار به‌ازای هر مشتری (نه هر VM) ---
        revenue_per_gb = float(getattr(self.system, "REVENUE_PER_GB", 5000.0))
        customers_seen = set(vm_customer)
        total_revenue = 0.0
        for cust_id in customers_seen:
            tier = self._customer_resolver.get_customer_tier(cust_id)
            price_mult = self.system.customer_tiers.get(tier, {}).get("price_multiplier", 1.0)
            size_gb = self._customer_resolver.get_customer_size_gb(cust_id)
            total_revenue += size_gb * revenue_per_gb * price_mult

        # --- هزینه: مجموع هزینه‌ی زیرساخت به‌ازای هر VM واقعاً استفاده‌شده ---
        total_cost = 0.0
        for vm_idx in range(len(vm_allocation)):
            vtype_idx = vm_type_allocation[vm_idx] if vm_idx < len(vm_type_allocation) else 0
            if vtype_idx >= len(vm_template):
                vtype_idx = 0
            vm_cost = float(vm_template[vtype_idx].get('cost', 0.0)) if vm_template else 0.0
            total_cost += vm_cost

        return total_revenue - total_cost

    def _calculate_energy(self, vm_allocation: List[int]) -> Tuple[float, Dict[int, float]]:
        total_energy = 0.0
        pm_usage: Dict[int, int] = {}
        for pm_idx in vm_allocation:
            pm_usage[pm_idx] = pm_usage.get(pm_idx, 0) + 1

        # ایجاد یک لیست از استفاده CPU برای "تمام" سرورها (حتی خاموش‌ها=0)
        pm_count = len(getattr(self.system, "pmDefinition", []))
        pm_util_list: List[float] = [0.0] * pm_count
        
        pm_defs = getattr(self.system, "pmDefinition", [])
        for pm_idx, count in pm_usage.items():
            if 0 <= pm_idx < len(pm_defs):
                cap = float(pm_defs[pm_idx].get("capacity", 10))
                util = min(1.0, count / max(1.0, cap))
                power = self.system.calculate_pm_power(pm_idx, util) if hasattr(self.system, 'calculate_pm_power') else 100.0 + 200.0 * (util ** 1.2)
                total_energy += power
                pm_util_list[pm_idx] = util # ذخیره استفاده CPU در لیست
                
        return total_energy, pm_util_list

    def _calculate_slav(self, pm_util_list: List[float], total_energy: float) -> Dict[str, float]:
            try:
                sla_metrics = compute_otf_pdm_slav_esv(
                    pm_util_history=pm_util_list, # حالا یک لیست پاس می‌دهیم نه دیکشنری
                    pm_capacity_threshold=float(getattr(self.system, "SLA_OVERLOAD_THRESHOLD", 0.90)),
                    energy_kwh_total=total_energy,
                    migration_time_s=float(getattr(self.system, "SLA_MIGRATION_TIME_S", 3.0)),
                    expected_migrations_per_overload=float(getattr(self.system, "SLA_EXPECTED_MIG_PER_OVERLOAD", 1.0)),
                    horizon_s=float(getattr(self.system, "SLA_HORIZON_S", 3600.0)),
                    sample_interval_s=float(getattr(self.system, "SAMPLE_INTERVAL_S", 1.0)),
                )
            except Exception as e:
                warnings.warn(f"SLA metrics calculation failed: {e}. Using defaults.")
                sla_metrics = {"OTF": 0.0, "PDM": 0.0, "SLAV": 0.0, "ESV": 0.0}
            return sla_metrics

    def _calculate_network_and_migration_costs(self, vm_allocation: List[int], prev_hosts: Optional[List[int]]) -> Tuple[float, int, float]:
        if len(vm_allocation) < 2:
            network_cost_units = 0.0
        else:
            network_cost_units = sum(
                random.randint(0, 4) * max(1, self.system.network_distance(vm_allocation[i], vm_allocation[(i + 1) % len(vm_allocation)]))
                for i in range(len(vm_allocation))
            )
        network_cost_money = network_cost_units * float(getattr(self.system, "NETWORK_COST_WEIGHT", 0.01))

        mig_count, mig_cost_units = 0, 0.0
        if prev_hosts and len(prev_hosts) == len(vm_allocation):
            for old_pm, new_pm in zip(prev_hosts, vm_allocation):
                if old_pm != new_pm:
                    mig_count += 1
                    hops = self.system.network_distance(int(old_pm), int(new_pm))
                    mig_cost_units += (hops + 1) * MIGRATION_UNIT_COST
        migration_cost_money = mig_cost_units * float(getattr(self.system, "MIGRATION_UNIT_COST", 0.5))
        return network_cost_money, mig_count, migration_cost_money

    def _calculate_replication_diversity_penalty(self, block_customer: List[int], block_chunk: List[int],
                                                   block_vm: List[int], vm_allocation: List[int]) -> float:
        """قید C5 (نرم): جریمه‌ی عدم‌پخش replica ها روی PM های متفاوت.
        قید C1 (سخت) اینجا جریمه نمی‌شود؛ باید در crossover/mutation ساختاری رعایت شود."""
        chunks: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i in range(len(block_vm)):
            key = (block_customer[i] if i < len(block_customer) else 0,
                   block_chunk[i] if i < len(block_chunk) else 0)
            chunks[key].append(block_vm[i])

        penalty = 0.0
        # نکته‌ی کالیبراسیون: وزن این جریمه عمداً کوچک نگه داشته شده (نه ۵۰ که در
        # نسخه‌ی اول بود) چون هدف رسمی Unavailability از قبل نگرانی واقعی
        # در‌دسترس‌بودن را با فرمول دقیق احتمالاتی (Eq.16-17 پایه) پوشش می‌دهد؛
        # این جریمه فقط یک فشار سبک محلی برای هدایت جستجوست، نه رقیب اصلی سود.
        DIVERSITY_PENALTY_WEIGHT = 5.0
        for _, vm_list in chunks.items():
            pms = {vm_allocation[v] for v in vm_list if 0 <= v < len(vm_allocation)}
            if len(pms) < len(vm_list):
                penalty += DIVERSITY_PENALTY_WEIGHT * (len(vm_list) - len(pms))
        return penalty

    def calculate(self, chromosome: Dict[str, List[int]]) -> Dict[str, Any]:
        if not self.system:
            return self._get_empty_result()

        vm_customer = chromosome.get('vm_customer', [])
        vm_allocation = chromosome.get('vm', [])
        vm_type_allocation = chromosome.get('vmtype', [])
        block_customer = chromosome.get('block_customer', [])
        block_chunk = chromosome.get('block_chunk', [])
        block_vm = chromosome.get('block', [])
        prev_hosts = chromosome.get('_prev_vm_host')

        total_profit = self._calculate_profit(vm_customer, vm_allocation, vm_type_allocation)
        total_energy, pm_util = self._calculate_energy(vm_allocation)
        sla_metrics = self._calculate_slav(pm_util, total_energy)
        slav = float(sla_metrics.get("SLAV", 0.0))
        unavailability = UnavailabilityMetrics.calculate(self.system, block_customer, block_chunk, block_vm, vm_allocation)

        network_cost, mig_count, migration_cost = self._calculate_network_and_migration_costs(vm_allocation, prev_hosts)
        carbon_footprint = SustainabilityMetrics.calculate_carbon_footprint(total_energy, self.energy_source_mix)
        diversity_penalty = self._calculate_replication_diversity_penalty(block_customer, block_chunk, block_vm, vm_allocation)

        total_profit -= diversity_penalty

        return {
            'objectives': {
                'profit': float(total_profit),
                'energy': float(total_energy),
                'slav':   float(slav),
                'unavailability': float(unavailability),
            },
            'diagnostics': {
                'sla_info': sla_metrics,
                'carbon_footprint': float(carbon_footprint),
                'network_cost_units': float(network_cost),
                'migration': {'count': int(mig_count), 'units': float(migration_cost)},
                'replication_diversity_penalty': float(diversity_penalty),
                'active_pms': int(len(pm_util)),
            }
        }

    def _get_empty_result(self) -> Dict[str, Any]:
        return {
            'objectives': {'profit': 0.0, 'energy': float('inf'), 'slav': float('inf'), 'unavailability': float('inf')},
            'diagnostics': {}
        }


def calculate_fitness(system: Any, chromosome: Dict[str, List[int]],
                       energy_source_mix: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """تابع اصلی برای محاسبه‌ی بردار اهداف.
    توجه: پارامترهای 'customer_idx' و 'weights' نسبت به نسخه‌ی قبلی حذف شدند
    چون دیگر معنا ندارند (اهداف دیگر با وزن ترکیب نمی‌شوند)."""
    calculator = FitnessCalculator(system, energy_source_mix)
    return calculator.calculate(chromosome)
