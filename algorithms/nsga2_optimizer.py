# -*- coding: utf-8 -*-
# algorithms/nsga2_optimizer.py
"""
NSGA-II روی بردار ۴هدفه‌ی قرارداد جدید fitness_calculator.py:

    max F1 = Profit
    min F2 = Energy
    min F3 = SLAV
    min F4 = Unavailability

ساختار کروموزوم نیز مطابق قرارداد جدید است:
    vm_customer / block_customer / block_chunk  ← ثابت‌های مسئله (از سیستم ساخته می‌شوند)
    vm / vmtype / block                          ← متغیرهای تصمیم (PM میزبان، نوع VM، VM میزبان replica)
"""
from __future__ import annotations
import logging
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from fitness_calculator import calculate_fitness
from .base_optimizer import BaseOptimizer
from utils.sla_metrics import compute_otf_pdm_slav_esv  # برای proxy سبک

logger = logging.getLogger(__name__)

# جهت‌های بهینه‌سازی اهداف (مطابق قرارداد fitness_calculator جدید)
MIN_OBJECTIVES = ['energy', 'slav', 'unavailability']
MAX_OBJECTIVES = ['profit']
ALL_OBJECTIVES = MAX_OBJECTIVES + MIN_OBJECTIVES


class NSGA2Optimizer(BaseOptimizer):
    """
    الگوریتم NSGA-II با فاز شتاب‌یافته Napm.
      - فاز گرم‌کردن (Warm-up) با ارزیابی سریع (Proxy) برای رتبه‌بندی اولیه.
      - ارزیابی کامل فقط برای بهترین افراد در فاز گرم‌کردن.
      - مرتب‌سازی غیرمغلوب + فاصله ازدحام روی ۴ هدف نهایی.
    """

    def __init__(self, system_model, **kwargs):
        super().__init__(system_model, **kwargs)
        self.population: List[Dict[str, List[int]]] = []
        self.vmNumber = self.system.vm_count
        self.pmNumber = self.system.pm_count
        self.blockNumber = self.system.blocks
        # بارگذاری تنظیمات از kwargs با مقادیر پیش‌فرض امن
        config = kwargs.get("nsga2_cfg", {}) if isinstance(kwargs, dict) else {}
        self.NAPM_PHASE_RATIO = float(config.get("napm_phase_ratio", 0.35))
        self.NAPM_TOPK_RATIO = float(config.get("napm_topk_ratio", 0.50))
        self.NAPM_RANDOM_KEEP = int(config.get("napm_random_keep", 2))
        self.population_size = int(config.get("population_size", 80))
        self.max_generations = int(config.get("max_generations", 120))

        # قالب‌های ثابت کروموزوم (متغیر تصمیم نیستند؛ از داده‌ی سیستم ساخته می‌شوند)
        self._vm_customer_template, self._block_customer_template, self._block_chunk_template = \
            self._build_customer_templates()

        logger.info("NSGA-II (Napm-accelerated, 4-objective) initialized")

    # ---------- ساخت قالب‌های ثابت مشتری/chunk ----------
    def _build_customer_templates(self) -> Tuple[List[int], List[int], List[int]]:
        """vm_customer برای هر VM و (block_customer, block_chunk) برای هر replica می‌سازد."""
        vm_list = list(getattr(self.system, "vm_per_customer_list", []) or [])
        if not vm_list:
            vpc = int(getattr(self.system, "vm_per_customer", 0) or 2)
            customers = int(getattr(self.system, "customers", 0) or 1)
            vm_list = [vpc] * max(1, customers)

        vm_customer: List[int] = []
        for cust_idx, cnt in enumerate(vm_list):
            vm_customer.extend([cust_idx] * int(cnt))
        if len(vm_customer) < self.vmNumber:
            pad = vm_customer[-1] if vm_customer else 0
            vm_customer.extend([pad] * (self.vmNumber - len(vm_customer)))
        vm_customer = vm_customer[:self.vmNumber]

        rf = max(1, int(getattr(self.system, "replication_factor", 3)))
        num_chunks = max(1, self.blockNumber // rf)

        # سهم هر مشتری از chunk ها متناسب با تعداد VM هایش
        vm_per_cust: Dict[int, int] = {}
        for c in vm_customer:
            vm_per_cust[c] = vm_per_cust.get(c, 0) + 1
        total_vms = max(1, len(vm_customer))

        block_customer: List[int] = []
        block_chunk: List[int] = []
        chunk_id = 0
        for cust_idx in sorted(vm_per_cust):
            chunks_c = max(1, round(num_chunks * vm_per_cust[cust_idx] / total_vms))
            for _ in range(chunks_c):
                for _ in range(rf):
                    block_customer.append(cust_idx)
                    block_chunk.append(chunk_id)
                chunk_id += 1
                if len(block_customer) >= self.blockNumber:
                    break
            if len(block_customer) >= self.blockNumber:
                break
        while len(block_customer) < self.blockNumber:
            block_customer.append(block_customer[-1] if block_customer else 0)
            block_chunk.append((block_chunk[-1] + 1) if block_chunk else 0)
        block_customer = block_customer[:self.blockNumber]
        block_chunk = block_chunk[:self.blockNumber]
        return vm_customer, block_customer, block_chunk

    # ---------- مقداردهی اولیه ----------
    def initialize_population(self) -> None:
        """یک جمعیت اولیه با راه‌حل‌های تصادفی ایجاد می‌کند."""
        self.population = [self._generate_random_solution() for _ in range(self.population_size)]

    def _generate_random_solution(self) -> Dict[str, List[int]]:
        """یک راه‌حل تصادفی و معتبر برای مسئله تولید می‌کند."""
        vm_allocation = [random.randint(0, self.pmNumber - 1) for _ in range(self.vmNumber)]
        vm_type_allocation = [random.randint(0, max(0, len(self.system.vmTemplate) - 1)) for _ in range(self.vmNumber)]
        block_allocation = [random.randint(0, max(0, self.vmNumber - 1)) for _ in range(self.blockNumber)]
        return {
            'vm_customer': list(self._vm_customer_template),
            'vm': vm_allocation, 'vmtype': vm_type_allocation,
            'block_customer': list(self._block_customer_template),
            'block_chunk': list(self._block_chunk_template),
            'block': block_allocation,
        }

    # ---------- اپراتورهای ژنتیکی (فقط روی متغیرهای تصمیم) ----------
    def _crossover(self, parent1: Dict[str, List[int]], parent2: Dict[str, List[int]], rate: float = 0.9) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
        """اپراتور ترکیب (Crossover) تک نقطه‌ای؛ بخش‌های ثابت از والد مربوطه کپی می‌شوند."""
        if random.random() > rate:
            return dict(parent1), dict(parent2)

        def crossover_list(list1: List[int], list2: List[int]) -> Tuple[List[int], List[int]]:
            if not list1 or not list2:
                return list(list1), list(list2)
            cut_point = random.randint(1, min(len(list1), len(list2)) - 1)
            return list1[:cut_point] + list2[cut_point:], list2[:cut_point] + list1[cut_point:]

        child1_vm, child2_vm = crossover_list(parent1['vm'], parent2['vm'])
        child1_type, child2_type = crossover_list(parent1['vmtype'], parent2['vmtype'])
        child1_block, child2_block = crossover_list(parent1['block'], parent2['block'])

        def fixed(ind: Dict[str, List[int]]) -> Dict[str, List[int]]:
            return {
                'vm_customer': list(ind.get('vm_customer', self._vm_customer_template)),
                'block_customer': list(ind.get('block_customer', self._block_customer_template)),
                'block_chunk': list(ind.get('block_chunk', self._block_chunk_template)),
            }

        f1, f2 = fixed(parent1), fixed(parent2)
        child1 = {'vm': child1_vm, 'vmtype': child1_type, 'block': child1_block, **f1}
        child2 = {'vm': child2_vm, 'vmtype': child2_type, 'block': child2_block, **f2}
        return child1, child2

    def _mutate(self, individual: Dict[str, List[int]], pm_rate: float = 0.1, type_rate: float = 0.05, blk_rate: float = 0.08) -> Dict[str, List[int]]:
        """اپراتور جهش (Mutation) فقط روی متغیرهای تصمیم (vm/vmtype/block)."""
        mutated = {
            'vm_customer': list(individual.get('vm_customer', self._vm_customer_template)),
            'vm': list(individual['vm']), 'vmtype': list(individual['vmtype']),
            'block_customer': list(individual.get('block_customer', self._block_customer_template)),
            'block_chunk': list(individual.get('block_chunk', self._block_chunk_template)),
            'block': list(individual['block']),
        }

        for i in range(len(mutated['vm'])):
            if random.random() < pm_rate:
                mutated['vm'][i] = random.randint(0, self.pmNumber - 1)

        for i in range(len(mutated['vmtype'])):
            if random.random() < type_rate and self.system.vmTemplate:
                mutated['vmtype'][i] = random.randint(0, len(self.system.vmTemplate) - 1)

        for i in range(len(mutated['block'])):
            if random.random() < blk_rate and self.vmNumber > 0:
                mutated['block'][i] = random.randint(0, self.vmNumber - 1)

        return mutated

    def _tournament_selection(self, population: List[Dict[str, List[int]]], fitness_values: List[Dict[str, Any]], k: int = 2) -> int:
        """انتخاب والد از طریق مسابقه بر اساس dominance (با fallback فاصله ازدحام)."""
        candidates_indices = random.sample(range(len(population)), k=k)
        best = candidates_indices[0]
        for idx in candidates_indices[1:]:
            if self.dominates(fitness_values[idx], fitness_values[best]):
                best = idx
            elif not self.dominates(fitness_values[best], fitness_values[idx]):
                if fitness_values[idx].get('crowding_distance', 0.0) > fitness_values[best].get('crowding_distance', 0.0):
                    best = idx
        return best

    # ---------- نرمال‌سازی خروجی ارزیابی ----------
    @staticmethod
    def _flatten_eval(eval_result: Dict[str, Any]) -> Dict[str, Any]:
        """خروجی calculate_fitness را به کلیدهای تخت ۴هدفه تبدیل می‌کند (و ساختار اصلی را حفظ می‌کند)."""
        objectives = eval_result.get('objectives', {}) if isinstance(eval_result, dict) else {}
        flat = dict(eval_result) if isinstance(eval_result, dict) else {}
        for key in ALL_OBJECTIVES:
            if key in objectives:
                flat[key] = float(objectives[key])
        return flat

    # ---------- هسته اصلی NSGA-II ----------
    def dominates(self, fitness1: Dict[str, Any], fitness2: Dict[str, Any]) -> bool:
        """
        تسلط پارتو روی ۴ هدف نهایی:
        max profit / min energy / min slav / min unavailability
        """
        at_least_one_better = False
        for key in MIN_OBJECTIVES:
            val1 = float(fitness1.get(key, float('inf')))
            val2 = float(fitness2.get(key, float('inf')))
            if val1 > val2:
                return False
            if val1 < val2:
                at_least_one_better = True
        for key in MAX_OBJECTIVES:
            val1 = float(fitness1.get(key, float('-inf')))
            val2 = float(fitness2.get(key, float('-inf')))
            if val1 < val2:
                return False
            if val1 > val2:
                at_least_one_better = True
        return at_least_one_better

    def fast_non_dominated_sort(self, fitness_values: List[Dict[str, Any]]) -> List[List[int]]:
        """مرتب‌سازی سریع بدون تسلط برای دسته‌بندی جمعیت به جبهه‌های پارتو."""
        population_size = len(fitness_values)
        fronts: List[List[int]] = []
        first_front: List[int] = []
        domination_count = [0] * population_size
        dominated_solutions: List[List[int]] = [[] for _ in range(population_size)]

        for i in range(population_size):
            for j in range(i + 1, population_size):
                if self.dominates(fitness_values[i], fitness_values[j]):
                    domination_count[j] += 1
                    dominated_solutions[i].append(j)
                elif self.dominates(fitness_values[j], fitness_values[i]):
                    domination_count[i] += 1
                    dominated_solutions[j].append(i)
            if domination_count[i] == 0:
                first_front.append(i)

        fronts.append(first_front)
        current_front_index = 0
        while current_front_index < len(fronts) and fronts[current_front_index]:
            next_front: List[int] = []
            for p_index in fronts[current_front_index]:
                for q_index in dominated_solutions[p_index]:
                    domination_count[q_index] -= 1
                    if domination_count[q_index] == 0:
                        next_front.append(q_index)
            fronts.append(next_front)
            current_front_index += 1

        return fronts[:-1]  # آخرین جبهه همیشه خالی است

    def calculate_crowding_distance(self, front: List[int], fitness_values: List[Dict[str, Any]]) -> None:
        """محاسبه فاصله ازدحام (Crowding Distance) روی ۴ هدف نهایی."""
        if not front:
            return

        for individual_index in front:
            fitness_values[individual_index]['crowding_distance'] = 0.0

        for objective in ALL_OBJECTIVES:
            worst = float('inf') if objective in MIN_OBJECTIVES else float('-inf')
            front.sort(key=lambda i: fitness_values[i].get(objective, worst))

            fitness_values[front[0]]['crowding_distance'] = float('inf')
            fitness_values[front[-1]]['crowding_distance'] = float('inf')

            if len(front) > 2:
                min_obj_val = fitness_values[front[0]].get(objective, worst)
                max_obj_val = fitness_values[front[-1]].get(objective, worst)
                if max_obj_val == min_obj_val:
                    continue  # جلوگیری از تقسیم بر صفر

                for j in range(1, len(front) - 1):
                    distance = (fitness_values[front[j + 1]].get(objective, worst) - fitness_values[front[j - 1]].get(objective, worst))
                    fitness_values[front[j]]['crowding_distance'] += distance / (max_obj_val - min_obj_val)

    def nsga2_selection(self, population: List[Dict[str, List[int]]],
                        fitness_values: List[Dict[str, Any]]) -> List[Dict[str, List[int]]]:
        """انتخاب نسل بعد بر اساس جبهه‌های پارتو و فاصله ازدحام."""
        fronts = self.fast_non_dominated_sort(fitness_values)
        for front in fronts:
            self.calculate_crowding_distance(front, fitness_values)

        new_population: List[Dict[str, List[int]]] = []
        for front in fronts:
            if len(new_population) + len(front) <= self.population_size:
                new_population.extend([population[i] for i in front])
            else:
                remaining_slots = self.population_size - len(new_population)
                front.sort(key=lambda i: fitness_values[i].get('crowding_distance', 0.0), reverse=True)
                new_population.extend([population[i] for i in front[:remaining_slots]])
                break
        return new_population

    # ---------- ارزیابی سریع (Proxy) ----------
    def _proxy_fitness(self, individual: Dict[str, List[int]]) -> Dict[str, Any]:
        """یک امتیاز اسکالر سریع فقط برای رتبه‌بندی فاز گرم‌کردن (نه برای dominance)."""
        vm_allocation = individual.get('vm', [])
        block_allocation = individual.get('block', [])
        active_pms = len(set(vm_allocation)) if vm_allocation else 0

        # محاسبه جریمه نقض تکرار (Replication)
        replication_factor = int(getattr(self.system, "replication_factor", getattr(self.system, "replicationFactor", 3)))
        replication_penalty = 0
        if replication_factor > 1 and block_allocation:
            groups: Dict[int, List[int]] = {}
            for i, v in enumerate(block_allocation):
                groups.setdefault(i // replication_factor, []).append(v)
            for replicas in groups.values():
                pms_for_replicas = [vm_allocation[idx] for idx in replicas if 0 <= idx < len(vm_allocation)]
                if len(set(pms_for_replicas)) < replication_factor:
                    replication_penalty += 1

        # محاسبه SLAV/ESV به صورت سبک
        sla_metrics = compute_otf_pdm_slav_esv(
            pm_util_history={0: [0.75] * 40, 1: [0.85] * 40},
            pm_capacity_threshold=0.9,
            energy_kwh_total=active_pms * 10.0,
            migration_time_s=2.0,
            expected_migrations_per_overload=1.0,
            horizon_s=1200.0,
        )
        slav = float(sla_metrics.get("SLAV", 0.0))
        esv = float(sla_metrics.get("ESV", 0.0))

        proxy_score = (active_pms * 1.0) + (replication_penalty * 2.0) + (slav * 10.0) + (esv * 5.0)
        return {'fitness': proxy_score, 'active_pms': active_pms, 'repl_violation': replication_penalty, 'SLAV': slav, 'ESV': esv}

    # ---------- حلقه اصلی بهینه‌سازی ----------
    def optimize(self) -> Dict[str, Any]:
        """متد اصلی برای اجرای فرآیند بهینه‌سازی NSGA-II روی ۴ هدف نهایی."""
        logger.info("Starting NSGA-II optimization (Napm-accelerated, 4-objective).")
        start_time = time.time()
        self.initialize_population()
        convergence_history: List[float] = []

        napm_generations = int(max(1, round(self.max_generations * self.NAPM_PHASE_RATIO)))
        top_k_count = max(2, int(round(self.population_size * self.NAPM_TOPK_RATIO)))

        current_population = self.population

        for generation in range(self.max_generations):
            # --- فاز ارزیابی ---
            if generation < napm_generations:
                # فاز گرم‌کردن: ارزیابی سریع برای همه، ارزیابی کامل برای منتخبین
                proxy_fitness_values = [self._proxy_fitness(ind) for ind in current_population]
                ranked_indices = sorted(range(len(current_population)), key=lambda i: proxy_fitness_values[i]['fitness'])

                selected_for_full_eval = ranked_indices[:top_k_count]
                if len(current_population) > top_k_count and self.NAPM_RANDOM_KEEP > 0:
                    random_indices = random.sample(ranked_indices[top_k_count:], k=min(self.NAPM_RANDOM_KEEP, len(current_population) - top_k_count))
                    selected_for_full_eval.extend(random_indices)

                full_fitness_values: Dict[int, Dict[str, Any]] = {
                    i: self._flatten_eval(calculate_fitness(self.system,current_population[i]))
                    for i in selected_for_full_eval
                }

                # افراد ارزیابی‌نشده بدترین مقادیر ممکن را می‌گیرند تا در انتخاب حذف شوند
                worst_possible_fitness = {
                    'objectives': {'profit': float('-inf'), 'energy': float('inf'),
                                   'slav': float('inf'), 'unavailability': float('inf')},
                    'profit': float('-inf'), 'energy': float('inf'),
                    'slav': float('inf'), 'unavailability': float('inf'),
                }
                fitness_values = [full_fitness_values.get(i, worst_possible_fitness) for i in range(len(current_population))]
            else:
                # فاز اصلی: ارزیابی کامل برای همه
                fitness_values = [self._flatten_eval(calculate_fitness(self.system, ind)) for ind in current_population]

            # --- انتخاب و تولید نسل بعد ---
            selected_parents = self.nsga2_selection(current_population, fitness_values)

            offspring_population: List[Dict[str, List[int]]] = []
            while len(offspring_population) < self.population_size:
                p1_idx = self._tournament_selection(selected_parents, fitness_values, k=2) % len(selected_parents)
                p2_idx = self._tournament_selection(selected_parents, fitness_values, k=2) % len(selected_parents)
                parent1, parent2 = selected_parents[p1_idx], selected_parents[p2_idx]

                child1, child2 = self._crossover(parent1, parent2)
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)

                # ذخیره میزبان قبلی برای محاسبه هزینه مهاجرت
                child1['_prev_vm_host'] = parent1.get('vm')
                child2['_prev_vm_host'] = parent2.get('vm')

                offspring_population.extend([child1, child2])

            current_population = offspring_population[:self.population_size]

            # --- ثبت اطلاعات همگرایی (بهترین profit نسل) ---
            best_profit_now = max((fv.get('profit', float('-inf')) for fv in fitness_values), default=float('-inf'))
            convergence_history.append(float(best_profit_now))
            if generation % 10 == 0:
                logger.info(f"[Gen {generation}] best_profit={best_profit_now:.4f}")

        # --- ارزیابی نهایی و استخراج جبهه پارتو ---
        final_fitness_values = [self._flatten_eval(calculate_fitness(self.system, ind)) for ind in current_population]
        fronts = self.fast_non_dominated_sort(final_fitness_values)
        pareto_front_indices = fronts[0] if fronts else list(range(len(current_population)))

        pareto_front = []
        for i in pareto_front_indices:
            fv = final_fitness_values[i]
            pareto_front.append({
                'solution': {k: v for k, v in current_population[i].items() if not k.startswith('_')},
                'objectives': {
                    'profit': float(fv.get('profit', 0.0)),
                    'energy': float(fv.get('energy', 0.0)),
                    'slav': float(fv.get('slav', 0.0)),
                    'unavailability': float(fv.get('unavailability', 0.0)),
                },
                'diagnostics': fv.get('diagnostics', {}),
            })

        # بهترین راه‌حل بر اساس profit (فقط برای گزارش/داشبورد؛ جبهه‌ی کامل در pareto_front است)
        best_final_index = max(pareto_front_indices, key=lambda i: final_fitness_values[i].get('profit', float('-inf')))
        best_solution = current_population[best_final_index]
        best_fitness = final_fitness_values[best_final_index]
        execution_time = time.time() - start_time

        logger.info(
            f"NSGA-II finished in {execution_time:.2f}s | front_size={len(pareto_front)} | "
            f"best: profit={best_fitness.get('profit', 0):.4f}, energy={best_fitness.get('energy', 0):.4f}, "
            f"slav={best_fitness.get('slav', 0):.6f}, unavailability={best_fitness.get('unavailability', 0):.6f}"
        )

        return {
            'solution': best_solution,
            'fitness': best_fitness,
            'pareto_front': pareto_front,
            'convergence_history': convergence_history,
            'execution_time': execution_time,
            'generations': self.max_generations,
            'population_size': self.population_size,
        }
