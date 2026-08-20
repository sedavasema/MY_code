# -*- coding: utf-8 -*-
# algorithms/base_optimizer.py
"""
پایه‌ی مشترک برای همه‌ی بهینه‌سازها (NSGA-II و نسخه‌های آینده‌ی هیبرید).

اصلاح مهم نسبت به نسخه‌ی قبلی: قید سخت C2 (ظرفیت PM) که قبلاً فقط در
فرمول رسمی مسئله وجود داشت ولی در کد اجرا نمی‌شد (و باعث رشد بی‌رویه‌ی
VM و صعود کاذب نمودار سود می‌شد)، حالا به‌صورت ساختاری در تمام نقاطی که
VM جدید ساخته یا جابه‌جا می‌شود (تولید اولیه، رشد mutation، جایگزینی PM،
ترمیم بعد از crossover) اعمال می‌شود: انتخاب PM همیشه از میان PMهایی با
ظرفیت خالی انجام می‌گیرد.

ساختار کروموزوم (بدون تغییر نسبت به نسخه‌ی قبل):
    individual = {
        'customers': {
            c: {'vm_pm': [...], 'vm_type': [...], 'block_vm': [...]},
            ...
        },
        '_prev_vm_host': {...}   # اختیاری
    }
"""

from __future__ import annotations
import logging
import math
import random
from typing import Any, Dict, List, Tuple, Optional

from fitness_calculator import calculate_fitness
from core.system import CustomerTierResolver

logger = logging.getLogger(__name__)


class BaseOptimizer:
    """کلاس پایه برای تمام الگوریتم‌های بهینه‌سازی پروژه."""

    name: str = "base"

    def __init__(self, system: Any, **kwargs) -> None:
        self.system = system
        self.resolver = CustomerTierResolver(system.__dict__)
        self.customers: List[int] = list(range(int(getattr(system, "customers", 0))))
        if not self.customers:
            raise ValueError("System model must have at least one customer.")

        self.pmNumber: int = int(getattr(system, "pm_count", 0) or len(getattr(system, "pmDefinition", []) or []))
        if self.pmNumber <= 0:
            raise ValueError("Invalid pm_count for optimization.")
        self.vm_template_len = max(1, len(getattr(system, "vmTemplate", []) or []))

        # ظرفیت هر PM (تعداد VM قابل‌میزبانی) — برای اعمال ساختاری قید سخت C2
        pm_defs = getattr(system, "pmDefinition", []) or []
        self.pm_capacity: List[int] = [int(pm_defs[i].get("capacity", 10)) if i < len(pm_defs) else 10
                                        for i in range(self.pmNumber)]
        self.total_pm_capacity: int = sum(self.pm_capacity)
        total_capacity = self.total_pm_capacity

        self.min_vm: Dict[int, int] = {c: self.resolver.min_vm_for_customer(c) for c in self.customers}
        self.repl_factor: Dict[int, int] = {
            c: self.resolver.get_replication_factor_for_tier(self.resolver.get_customer_tier(c))
            for c in self.customers
        }
        self.chunk_count: Dict[int, int] = {
            c: max(1, math.ceil(self.resolver.get_customer_size_gb(c) / float(getattr(system, "CHUNK_SIZE_GB", 0.25))))
            for c in self.customers
        }
        self.total_replicas: Dict[int, int] = {c: self.chunk_count[c] * self.repl_factor[c] for c in self.customers}

        total_min_vm = sum(self.min_vm.values())
        if total_min_vm > total_capacity:
            logger.warning(
                f"Infeasible scale warning: total minVM ({total_min_vm}) exceeds total PM capacity "
                f"({total_capacity}). Increase pm_count or reduce customer count/size."
            )

        # شمارنده‌ی تشخیصی: چند بار مجبور شدیم قید C2 را نرم بشکنیم (باید نزدیک صفر باشد)
        self._capacity_fallback_count = 0

        self.seed: int = int(kwargs.get("seed", 42))
        random.seed(self.seed)

        logger.info(
            f"[{self.__class__.__name__}] Initialized: pm={self.pmNumber} (total capacity={total_capacity}), "
            f"customers={len(self.customers)}, total minVM={total_min_vm}, "
            f"total replicas={sum(self.total_replicas.values())}, seed={self.seed}"
        )

    # ==================== انتخاب PM با آگاهی از ظرفیت (اجرای ساختاری C2) ====================
    def _pick_pm(self, pm_load: List[int]) -> int:
        """
        یک PM با ظرفیت خالی به‌صورت تصادفی انتخاب و pm_load را به‌روزرسانی می‌کند.
        اگر همه‌ی PMها پر باشند (باید نادر باشد؛ نشانه‌ی نامناسب‌بودن مقیاس pm_count)،
        کم‌بارترین PM انتخاب می‌شود و شمارنده‌ی تشخیصی افزایش می‌یابد.
        """
        candidates = [p for p in range(self.pmNumber) if pm_load[p] < self.pm_capacity[p]]
        if candidates:
            chosen = random.choice(candidates)
        else:
            self._capacity_fallback_count += 1
            chosen = min(range(self.pmNumber), key=lambda p: pm_load[p] - self.pm_capacity[p])
        pm_load[chosen] += 1
        return chosen

    def _compute_pm_load(self, individual: Dict[str, Any]) -> List[int]:
        load = [0] * self.pmNumber
        for c in self.customers:
            for pm in individual['customers'][c]['vm_pm']:
                if 0 <= pm < self.pmNumber:
                    load[pm] += 1
        return load

    def _current_total_vms(self, individual: Dict[str, Any]) -> int:
        return sum(len(individual['customers'][c]['vm_pm']) for c in self.customers)

    # ==================== تولید راه‌حل تصادفی ====================
    def _generate_random_individual(self) -> Dict[str, Any]:
        """یک راه‌حل تصادفی معتبر (رعایت ساختاری C1، C2، C4) تولید می‌کند."""
        customers_data: Dict[int, Dict[str, List[int]]] = {}
        pm_load = [0] * self.pmNumber  # مشترک بین همه‌ی مشتریان این راه‌حل (ظرفیت PM کل سیستم است)

        for c in self.customers:
            n_vm = self.min_vm[c]
            vm_pm = [self._pick_pm(pm_load) for _ in range(n_vm)]
            vm_type = [random.randint(0, self.vm_template_len - 1) for _ in range(n_vm)]

            fR = self.repl_factor[c]
            fC = self.chunk_count[c]
            block_vm: List[int] = []
            for _x in range(fC):
                candidates = list(range(n_vm))
                random.shuffle(candidates)
                block_vm.extend(candidates[:fR])

            customers_data[c] = {'vm_pm': vm_pm, 'vm_type': vm_type, 'block_vm': block_vm}
        return {'customers': customers_data}

    # ==================== تبدیل به آرایه‌های مسطح (برای fitness_calculator) ====================
    def _flatten(self, individual: Dict[str, Any]) -> Dict[str, List[int]]:
        vm_customer: List[int] = []
        vm: List[int] = []
        vmtype: List[int] = []
        block_customer: List[int] = []
        block_chunk: List[int] = []
        block: List[int] = []
        prev_vm_host: List[int] = []

        offset = 0
        has_prev = '_prev_vm_host' in individual
        for c in self.customers:
            cd = individual['customers'][c]
            n_vm = len(cd['vm_pm'])
            vm_customer.extend([c] * n_vm)
            vm.extend(cd['vm_pm'])
            vmtype.extend(cd['vm_type'])

            if has_prev and c in individual['_prev_vm_host'] and len(individual['_prev_vm_host'][c]) == n_vm:
                prev_vm_host.extend(individual['_prev_vm_host'][c])
            else:
                prev_vm_host.extend(cd['vm_pm'])

            fR = self.repl_factor[c]
            for i, local_vm_idx in enumerate(cd['block_vm']):
                chunk_id = i // fR
                block_customer.append(c)
                block_chunk.append(chunk_id)
                block.append(offset + local_vm_idx)

            offset += n_vm

        return {
            'vm_customer': vm_customer, 'vm': vm, 'vmtype': vmtype,
            'block_customer': block_customer, 'block_chunk': block_chunk, 'block': block,
            '_prev_vm_host': prev_vm_host,
        }

    # ==================== ارزیابی ====================
    def evaluate_fitness(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        flat = self._flatten(individual)
        return calculate_fitness(self.system, flat)

    def _proxy_fitness(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        """ارزیابی سریع (Napm) برای فاز warm-up."""
        active_pms = set()
        diversity_violations = 0
        for c in self.customers:
            cd = individual['customers'][c]
            vm_pm = cd['vm_pm']
            active_pms.update(vm_pm)
            fR = self.repl_factor[c]
            for i in range(0, len(cd['block_vm']), fR):
                group = cd['block_vm'][i:i + fR]
                pms = {vm_pm[v] for v in group if 0 <= v < len(vm_pm)}
                if len(pms) < len(group):
                    diversity_violations += 1
        score = len(active_pms) * 1.0 + diversity_violations * 2.0
        return {'proxy_score': score, 'active_pms': len(active_pms), 'diversity_violations': diversity_violations}

    # ==================== هسته‌ی NSGA-II (مشترک) ====================
    def dominates(self, obj1: Dict[str, float], obj2: Dict[str, float]) -> bool:
        at_least_one_better = False
        p1, p2 = obj1.get('profit', 0.0), obj2.get('profit', 0.0)
        if p1 < p2: return False
        if p1 > p2: at_least_one_better = True
        for key in ('energy', 'slav', 'unavailability'):
            v1, v2 = obj1.get(key, float('inf')), obj2.get(key, float('inf'))
            if v1 > v2: return False
            if v1 < v2: at_least_one_better = True
        return at_least_one_better

    def fast_non_dominated_sort(self, objectives_list: List[Dict[str, float]]) -> List[List[int]]:
        N = len(objectives_list)
        fronts: List[List[int]] = []
        first_front: List[int] = []
        dom_count = [0] * N
        dominated: List[List[int]] = [[] for _ in range(N)]

        for i in range(N):
            for j in range(i + 1, N):
                if self.dominates(objectives_list[i], objectives_list[j]):
                    dom_count[j] += 1
                    dominated[i].append(j)
                elif self.dominates(objectives_list[j], objectives_list[i]):
                    dom_count[i] += 1
                    dominated[j].append(i)
            if dom_count[i] == 0:
                first_front.append(i)

        fronts.append(first_front)
        idx = 0
        while idx < len(fronts) and fronts[idx]:
            next_front: List[int] = []
            for p in fronts[idx]:
                for q in dominated[p]:
                    dom_count[q] -= 1
                    if dom_count[q] == 0:
                        next_front.append(q)
            fronts.append(next_front)
            idx += 1
        return fronts[:-1]

    def calculate_crowding_distance(self, front: List[int], objectives_list: List[Dict[str, float]],
                                     crowding: Dict[int, float]) -> None:
        if not front:
            return
        for i in front:
            crowding[i] = 0.0
        min_objs = ['energy', 'slav', 'unavailability']
        max_objs = ['profit']
        for obj in min_objs + max_objs:
            front_sorted = sorted(front, key=lambda i: objectives_list[i].get(obj, float('inf')))
            crowding[front_sorted[0]] = float('inf')
            crowding[front_sorted[-1]] = float('inf')
            if len(front_sorted) > 2:
                mn = objectives_list[front_sorted[0]].get(obj, 0.0)
                mx = objectives_list[front_sorted[-1]].get(obj, 0.0)
                if mx == mn:
                    continue
                for j in range(1, len(front_sorted) - 1):
                    val = objectives_list[front_sorted[j]].get(obj, 0.0)
                    crowding[front_sorted[j]] += (val - mn) / (mx - mn)

    def nsga2_selection(self, population: List[Dict[str, Any]],
                         objectives_list: List[Dict[str, float]]) -> Tuple[List[Dict[str, Any]], Dict[int, int], Dict[int, float]]:
        fronts = self.fast_non_dominated_sort(objectives_list)
        rank: Dict[int, int] = {}
        crowding: Dict[int, float] = {}
        for r, front in enumerate(fronts):
            for i in front:
                rank[i] = r
            self.calculate_crowding_distance(front, objectives_list, crowding)

        pop_size = len(population)
        selected: List[Dict[str, Any]] = []
        selected_rank: Dict[int, int] = {}
        selected_crowd: Dict[int, float] = {}
        new_idx = 0
        for front in fronts:
            if len(selected) + len(front) <= pop_size:
                for i in front:
                    selected.append(population[i])
                    selected_rank[new_idx] = rank[i]
                    selected_crowd[new_idx] = crowding.get(i, 0.0)
                    new_idx += 1
            else:
                remain = pop_size - len(selected)
                front_sorted = sorted(front, key=lambda i: crowding.get(i, 0.0), reverse=True)
                for i in front_sorted[:remain]:
                    selected.append(population[i])
                    selected_rank[new_idx] = rank[i]
                    selected_crowd[new_idx] = crowding.get(i, 0.0)
                    new_idx += 1
                break
        return selected, selected_rank, selected_crowd

    # ==================== عملگرهای ژنتیکی (دو-فازی، per-customer، آگاه از ظرفیت PM) ====================
    def crossover(self, p1: Dict[str, Any], p2: Dict[str, Any], rate: float = 0.9) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if random.random() > rate:
            return self._deep_copy(p1), self._deep_copy(p2)

        c1: Dict[str, Any] = {'customers': {}}
        c2: Dict[str, Any] = {'customers': {}}
        load1 = [0] * self.pmNumber
        load2 = [0] * self.pmNumber

        for c in self.customers:
            p1c, p2c = p1['customers'][c], p2['customers'][c]

            # ---- فاز ۱: VM-chromosome ----
            len1, len2 = len(p1c['vm_pm']), len(p2c['vm_pm'])
            j_vm = random.randint(0, min(len1, len2))
            c1_vm_pm = p1c['vm_pm'][:j_vm] + p2c['vm_pm'][j_vm:]
            c1_vm_type = p1c['vm_type'][:j_vm] + p2c['vm_type'][j_vm:]
            c2_vm_pm = p2c['vm_pm'][:j_vm] + p1c['vm_pm'][j_vm:]
            c2_vm_type = p2c['vm_type'][:j_vm] + p1c['vm_type'][j_vm:]

            # ثبت بار PM ناشی از ژن‌های به‌ارث‌رسیده از والدین (قبل از هر افزودن جدید)
            for pm in c1_vm_pm:
                if 0 <= pm < self.pmNumber: load1[pm] += 1
            for pm in c2_vm_pm:
                if 0 <= pm < self.pmNumber: load2[pm] += 1

            # اعمال قید سخت C4 (با آگاهی از ظرفیت PM هنگام افزودن)
            self._enforce_min_vm(c, c1_vm_pm, c1_vm_type, load1)
            self._enforce_min_vm(c, c2_vm_pm, c2_vm_type, load2)

            # ---- فاز ۲: Block-chromosome ----
            len_b = len(p1c['block_vm'])
            j_block = random.randint(0, len_b)
            c1_block = p1c['block_vm'][:j_block] + p2c['block_vm'][j_block:]
            c2_block = p2c['block_vm'][:j_block] + p1c['block_vm'][j_block:]

            fR = self.repl_factor[c]
            c1_vm_pm, c1_vm_type, c1_block = self._repair_c1(c1_vm_pm, c1_vm_type, c1_block, fR, load1)
            c2_vm_pm, c2_vm_type, c2_block = self._repair_c1(c2_vm_pm, c2_vm_type, c2_block, fR, load2)

            c1['customers'][c] = {'vm_pm': c1_vm_pm, 'vm_type': c1_vm_type, 'block_vm': c1_block}
            c2['customers'][c] = {'vm_pm': c2_vm_pm, 'vm_type': c2_vm_type, 'block_vm': c2_block}

        return c1, c2

    def _enforce_min_vm(self, c: int, vm_pm: List[int], vm_type: List[int], pm_load: List[int]) -> None:
        """قید سخت C4، با انتخاب PM آگاه از ظرفیت (قید C2)."""
        while len(vm_pm) < self.min_vm[c]:
            vm_pm.append(self._pick_pm(pm_load))
            vm_type.append(random.randint(0, self.vm_template_len - 1))

    def _repair_c1(self, vm_pm: List[int], vm_type: List[int], block_vm: List[int], fR: int,
                    pm_load: List[int]) -> Tuple[List[int], List[int], List[int]]:
        n_vm = len(vm_pm)
        block_vm = [(v if 0 <= v < n_vm else random.randint(0, n_vm - 1)) for v in block_vm]

        repaired: List[int] = list(block_vm)
        for start in range(0, len(repaired), fR):
            group = repaired[start:start + fR]
            used: set = set()
            for k, v in enumerate(group):
                if v in used:
                    candidates = [x for x in range(n_vm) if x not in used]
                    if not candidates:
                        # رشد اضطراری (نادر): با آگاهی از ظرفیت PM
                        vm_pm.append(self._pick_pm(pm_load))
                        vm_type.append(random.randint(0, self.vm_template_len - 1))
                        n_vm += 1
                        candidates = [n_vm - 1]
                    new_v = random.choice(candidates)
                    group[k] = new_v
                    used.add(new_v)
                else:
                    used.add(v)
            repaired[start:start + fR] = group
        return vm_pm, vm_type, repaired

    def mutate(self, individual: Dict[str, Any], pm_rate: float = 0.1, type_rate: float = 0.05,
               block_rate: float = 0.08, growth_rate: float = 0.05) -> Dict[str, Any]:
        """
        نکته‌ی کالیبراسیون مهم: growth_rate از ⅓ (مقدار پیش‌فرض کلاسیک این نوع
        mutation در ادبیات) به ۰.۰۵ کاهش یافت. طبق مدل اقتصادی جدید (درآمد
        ثابت به‌ازای مشتری، هزینه به‌ازای هر VM)، رشد بی‌رویه فقط هزینه اضافه
        می‌کند مگر واقعاً برای اهداف دیگر (انرژی/SLAV/Unavailability) لازم
        باشد. نرخ رشد بالا باعث می‌شد جمعیت همیشه به‌سمت سقف ظرفیت کل سیستم
        سوق پیدا کند و سود را به‌طور سیستماتیک منفی نگه دارد.
        """
        result: Dict[str, Any] = {'customers': {}}
        # بار فعلی PM را یک‌بار برای کل راه‌حل محاسبه و در طول جهش به‌روز نگه می‌داریم
        pm_load = self._compute_pm_load(individual)
        total_load = sum(pm_load)  # برای اعمال سقف صریح رشد (جلوگیری از رشد بی‌نهایت VM)

        for c in self.customers:
            cd = individual['customers'][c]
            vm_pm = list(cd['vm_pm'])
            vm_type = list(cd['vm_type'])
            block_vm = list(cd['block_vm'])
            fR = self.repl_factor[c]

            # (الف) VM growth/shrink — با سقف صریح ظرفیت کل سیستم (C2)
            r = random.random()
            if r < growth_rate:
                if total_load < self.total_pm_capacity:
                    vm_pm.append(self._pick_pm(pm_load))
                    vm_type.append(random.randint(0, self.vm_template_len - 1))
                    total_load += 1
                # وگرنه رشد رد می‌شود: سیستم به سقف ظرفیت کل رسیده (نه فقط یک PM)
            elif r < 2 * growth_rate:
                if len(vm_pm) - 1 >= self.min_vm[c]:
                    k = random.randrange(len(vm_pm))
                    removed_pm = vm_pm[k]
                    if 0 <= removed_pm < self.pmNumber:
                        pm_load[removed_pm] = max(0, pm_load[removed_pm] - 1)
                    total_load -= 1
                    del vm_pm[k]
                    del vm_type[k]
                    new_block = []
                    for v in block_vm:
                        if v == k:
                            new_block.append(random.randint(0, len(vm_pm) - 1))
                        elif v > k:
                            new_block.append(v - 1)
                        else:
                            new_block.append(v)
                    block_vm = new_block

            # (ب) VM replace — با آگاهی از ظرفیت PM (آزادسازی بار قدیم، تخصیص بار جدید)
            for i in range(len(vm_pm)):
                if random.random() < pm_rate:
                    old_pm = vm_pm[i]
                    if 0 <= old_pm < self.pmNumber:
                        pm_load[old_pm] = max(0, pm_load[old_pm] - 1)
                    vm_pm[i] = self._pick_pm(pm_load)
            for i in range(len(vm_type)):
                if random.random() < type_rate:
                    vm_type[i] = random.randint(0, self.vm_template_len - 1)

            # (ج) Block replace (رعایت C1)
            n_vm = len(vm_pm)
            for start in range(0, len(block_vm), fR):
                group_slice = slice(start, start + fR)
                group = block_vm[group_slice]
                used = set(group)
                for k in range(len(group)):
                    if random.random() < block_rate:
                        used.discard(group[k])
                        candidates = [x for x in range(n_vm) if x not in used]
                        if candidates:
                            group[k] = random.choice(candidates)
                        used.add(group[k])
                block_vm[group_slice] = group

            result['customers'][c] = {'vm_pm': vm_pm, 'vm_type': vm_type, 'block_vm': block_vm}
        return result

    @staticmethod
    def _deep_copy(individual: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'customers': {
                c: {'vm_pm': list(cd['vm_pm']), 'vm_type': list(cd['vm_type']), 'block_vm': list(cd['block_vm'])}
                for c, cd in individual['customers'].items()
            }
        }
