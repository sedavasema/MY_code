# -*- coding: utf-8 -*-
# algorithms/nsga3_optimizer.py
"""
NSGA-III روی بردار ۴هدفه.
تفاوت با NSGA-II: استفاده از نقاط مرجع (Reference Points) به جای فاصله ازدحام (Crowding Distance)
برای حفظ تنوع در فضای ۴ بعدی (Many-objective).
"""

from __future__ import annotations
import logging
import math
import random
import time
import numpy as np
from typing import Any, Dict, List, Tuple

from .nsga2_optimizer import NSGA2Optimizer, ALL_OBJECTIVES
from fitness_calculator import calculate_fitness

logger = logging.getLogger(__name__)

class NSGA3Optimizer(NSGA2Optimizer):
    """
    الگوریتم NSGA-III با فاز شتاب‌یافته Napm.
    تمام عملگرهای ژنتیکی و فاز Proxy از کلاس NSGA2Optimizer به ارث برده شده‌اند.
    فقط متد انتخاب (Selection) بازنویسی شده است.
    """

    def __init__(self, system_model, **kwargs):
        super().__init__(system_model, **kwargs)
        
        # تنظیمات نقاط مرجع برای NSGA-III
        # برای ۴ هدف، p=12 حدود ۴۵۵ نقطه مرجع تولید می‌کند که برای جمعیت ۸۰ تا ۱۰۰ عالی است.
        self.num_objectives = len(ALL_OBJECTIVES) # ۴ هدف
        self.num_partitions = int(kwargs.get("nsga3_cfg", {}).get("num_partitions", 12))
        
        # تولید نقاط مرجع (Das-Dennis Method)
        self.reference_points = self._generate_reference_points(self.num_objectives, self.num_partitions)
        logger.info(f"NSGA-III initialized with {len(self.reference_points)} reference points.")

    # =================== تولید نقاط مرجع (Das-Dennis) ===================
    def _generate_reference_points(self, M: int, p: int) -> np.ndarray:
        """
        تولید نقاط مرجع روی یک ابرصفحه (Hyperplane) نرمال‌شده.
        M: تعداد اهداف (۴)
        p: تعداد تقسیم‌بندی‌ها روی هر محور
        """
        def _recursive_combinations(remaining_vars: int, remaining_sum: int, current_comb: List[float]):
            if remaining_vars == 1:
                yield current_comb + [remaining_sum / p]
            else:
                for i in range(remaining_sum + 1):
                    yield from _recursive_combinations(remaining_vars - 1, remaining_sum - i, current_comb + [i / p])

        points = list(_recursive_combinations(M, p, []))
        return np.array(points)

    # =================== نرمال‌سازی اهداف ===================
    def _normalize_objectives(self, objectives_list: List[Dict[str, float]], front_indices: List[int]) -> np.ndarray:
        """
        نرمال‌سازی مقادیر اهداف برای اعضای جبهه پارتو (زیرا مقیاس سود با انرژی متفاوت است).
        """
        # استخراج مقادیر اهداف برای جبهه فعلی
        front_objs = np.array([[objectives_list[i].get(obj, 0.0) for obj in ALL_OBJECTIVES] for i in front_indices])
        
        # ۱. پیدا کردن نقطه ایده‌آل (Ideal Point - مینیمم‌ها)
        ideal_point = np.min(front_objs, axis=0)
        
        # کم کردن نقطه ایده‌آل از همه مقادیر
        translated_objs = front_objs - ideal_point

        # ۲. پیدا کردن نقاط افراطی (Extreme Points) برای محاسبه interceptor
        # (برای سادگی و جلوگیری از خطاهای ریاضی، از ماکزیمم استفاده می‌کنیم)
        max_point = np.max(translated_objs, axis=0)
        max_point[max_point == 0] = 1e-6 # جلوگیری از تقسیم بر صفر
        
        # نرمال‌سازی مقادیر
        normalized_objs = translated_objs / max_point
        return normalized_objs

    # =================== پیوستن (Association) به نقاط مرجع ===================
    def _associate_to_reference_points(self, normalized_objs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        هر راه‌حل را به نزدیک‌ترین نقطه مرجع متصل می‌کند.
        """
        num_solutions = normalized_objs.shape[0]
        associations = np.zeros(num_solutions, dtype=int)
        distances = np.zeros(num_solutions)
        
        for i in range(num_solutions):
            sol = normalized_objs[i]
            min_dist = float('inf')
            best_rp = 0
            for j, rp in enumerate(self.reference_points):
                # محاسبه فاصله عمود (Perpendicular Distance)
                # d = || sol - (sol . rp) rp ||
                dot_product = np.dot(sol, rp)
                proj = dot_product * rp
                dist = np.linalg.norm(sol - proj)
                if dist < min_dist:
                    min_dist = dist
                    best_rp = j
            associations[i] = best_rp
            distances[i] = min_dist
            
        return associations, distances

    # =================== انتخاب NSGA-III (جایگزین Selection NSGA-II) ===================
    def nsga3_selection(self, population: List[Dict[str, Any]], 
                       fitness_values: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        انتخاب نسل بعد بر اساس جبهه‌های پارتو و نقاط مرجع.
        """
        fronts = self.fast_non_dominated_sort(fitness_values)
        
        new_population: List[Dict[str, Any]] = []
        remaining_indices: List[int] = []
        
        # ۱. پر کردن جمعیت جدید تا جایی که یک جبهه کامل جا نشود
        for front in fronts:
            if len(new_population) + len(front) <= self.population_size:
                new_population.extend([population[i] for i in front])
            else:
                remaining_indices = front
                break
                
        # ۲. اگر جمعیت هنوز پر نشده، از جبهه آخر با منطق NSGA-III انتخاب می‌کنیم
        if len(new_population) < self.population_size and remaining_indices:
            needed = self.population_size - len(new_population)
            
            # نرمال‌سازی اهداف جبهه آخر
            normalized_objs = self._normalize_objectives(fitness_values, remaining_indices)
            
            # اتصال راه‌حل‌ها به نقاط مرجع
            associations, _ = self._associate_to_reference_points(normalized_objs)
            
            # شمارش تعداد اعضای متصل به هر نقطه مرجع در جمعیت جدید (Niche Count)
            niche_counts = np.zeros(len(self.reference_points), dtype=int)
            
            # انتخاب اعضای باقی‌مانده بر اساس نقاط مرجع خلوت‌تر
            selected_from_remaining = set()
            while len(selected_from_remaining) < needed:
                # پیدا کردن نقاط مرجعی که niche count کمتری دارند
                min_niche = np.min(niche_counts)
                candidate_rps = np.where(niche_counts == min_niche)[0]
                chosen_rp = random.choice(candidate_rps)
                
                # پیدا کردن راه‌حل‌های باقی‌مانده که به این نقطه مرجع وصل شده‌اند
                candidate_sols = [idx for idx in remaining_indices if associations[remaining_indices.index(idx)] == chosen_rp and idx not in selected_from_remaining]
                
                if candidate_sols:
                    chosen_sol = random.choice(candidate_sols)
                    selected_from_remaining.add(chosen_sol)
                    niche_counts[chosen_rp] += 1
                else:
                    # اگر هیچ راه‌حلی به این نقطه وصل نبود، نقطه را "پر" فرض می‌کنیم
                    niche_counts[chosen_rp] = self.population_size 
            
            new_population.extend([population[i] for i in selected_from_remaining])
            
        return new_population

    # =================== بازنویسی حلقه اصلی (Override optimize) ===================
    def optimize(self) -> Dict[str, Any]:
        """
        متد اصلی برای اجرای فرآیند بهینه‌سازی NSGA-III.
        این متد دقیقاً نسخه NSGA-II است با این تفاوت که از nsga3_selection استفاده می‌کند.
        """
        logger.info("Starting NSGA-III optimization (Napm-accelerated, 4-objective).")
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

            # --- انتخاب و تولید نسل بعد (اینجا از NSGA-III استفاده می‌کنیم) ---
            selected_parents = self.nsga3_selection(current_population, fitness_values)

            offspring_population: List[Dict[str, List[int]]] = []
            while len(offspring_population) < self.population_size:
                p1_idx = self._tournament_selection(selected_parents, fitness_values, k=2) % len(selected_parents)
                p2_idx = self._tournament_selection(selected_parents, fitness_values, k=2) % len(selected_parents)
                parent1, parent2 = selected_parents[p1_idx], selected_parents[p2_idx]

                child1, child2 = self._crossover(parent1, parent2)
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)

                child1['_prev_vm_host'] = parent1.get('vm')
                child2['_prev_vm_host'] = parent2.get('vm')

                offspring_population.extend([child1, child2])

            current_population = offspring_population[:self.population_size]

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

        best_final_index = max(pareto_front_indices, key=lambda i: final_fitness_values[i].get('profit', float('-inf')))
        best_solution = current_population[best_final_index]
        best_fitness = final_fitness_values[best_final_index]
        execution_time = time.time() - start_time

        logger.info(
            f"NSGA-III finished in {execution_time:.2f}s | front_size={len(pareto_front)} | "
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