# -*- coding: utf-8 -*-
# algorithms/moaco_optimizer.py
"""
MOACO (Multi-Objective Ant Colony Optimization) برای VMP گسسته.
این الگوریتم از یک ماتریس فرومون برای یادگیری تخصیص‌های خوب (VM به PM) استفاده می‌کند.
از یک آرشیو خارجی برای نگهداری جبهه پارتو بهره می‌برد.
"""

from __future__ import annotations
import logging
import random
import time
import numpy as np
from typing import Any, Dict, List, Tuple

from fitness_calculator import calculate_fitness
from .nsga2_optimizer import NSGA2Optimizer

logger = logging.getLogger(__name__)

# جهت‌های بهینه‌سازی
MIN_OBJECTIVES = ['energy', 'slav', 'unavailability']
MAX_OBJECTIVES = ['profit']
ALL_OBJECTIVES = MAX_OBJECTIVES + MIN_OBJECTIVES


class MOACOOptimizer(NSGA2Optimizer):
    """
    الگوریتم MOACO با مدیریت آرشیو پارتو و ماتریس فرومون.
    """

    def __init__(self, system_model, **kwargs):
        super().__init__(system_model, **kwargs)
        config = kwargs.get("aco_cfg", {}) if isinstance(kwargs, dict) else {}
        
        self.colony_size = int(config.get("ants", 50))
        self.max_iterations = int(config.get("max_iterations", 120))
        self.alpha = float(config.get("alpha", 1.0))      # وزن فرومون
        self.beta = float(config.get("beta", 3.0))         # وزن هیوریستیک
        self.rho = float(config.get("rho", 0.5))           # نرخ تبخیر فرومون
        self.q = float(config.get("q", 1.0))               # ضریب فرومون ریخته‌شده
        self.archive_limit = int(config.get("archive_limit", 100))
        
        # ماتریس فرومون اولیه: [vm_index, pm_index]
        self.pheromone_matrix = np.ones((self.vmNumber, self.pmNumber)) * 0.1
        
        logger.info(f"MOACO initialized: ants={self.colony_size}, max_iter={self.max_iterations}")

    # =================== منطق پارتو (تسلط) ===================
    def _dominates(self, obj1: Dict[str, float], obj2: Dict[str, float]) -> bool:
        at_least_one_better = False
        for key in MIN_OBJECTIVES:
            v1, v2 = obj1.get(key, float('inf')), obj2.get(key, float('inf'))
            if v1 > v2: return False
            if v1 < v2: at_least_one_better = True
        for key in MAX_OBJECTIVES:
            v1, v2 = obj1.get(key, float('-inf')), obj2.get(key, float('-inf'))
            if v1 < v2: return False
            if v1 > v2: at_least_one_better = True
        return at_least_one_better

    @staticmethod
    def _flatten_eval(eval_result: Dict[str, Any]) -> Dict[str, Any]:
        objectives = eval_result.get('objectives', {}) if isinstance(eval_result, dict) else {}
        flat = dict(eval_result) if isinstance(eval_result, dict) else {}
        for key in ALL_OBJECTIVES:
            if key in objectives:
                flat[key] = float(objectives[key])
        return flat

    def _update_archive(self, archive: List[Dict[str, Any]], new_solutions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """اضافه کردن راه‌حل‌های جدید به آرشیو و حذف راه‌حل‌های مغلوب شده."""
        temp_archive = list(archive)
        for new_sol in new_solutions:
            new_obj = new_sol.get('objectives', new_sol)
            is_dominated = False
            for arch_sol in temp_archive:
                arch_obj = arch_sol.get('objectives', arch_sol)
                if self._dominates(arch_obj, new_obj):
                    is_dominated = True
                    break
            if not is_dominated:
                temp_archive = [arch for arch in temp_archive if not self._dominates(new_obj, arch.get('objectives', arch))]
                temp_archive.append(new_sol)
        if len(temp_archive) > self.archive_limit:
            temp_archive = random.sample(temp_archive, self.archive_limit)
        return temp_archive

    # =================== ساخت راه‌حل توسط مورچه ===================
    def _construct_solution(self) -> Dict[str, List[int]]:
        """یک مورچه یک راه‌حل کامل می‌سازد با استفاده از فرومون و هیوریستیک."""
        vm_allocation = []
        pm_load = [0] * self.pmNumber
        
        for vm_idx in range(self.vmNumber):
            probabilities = []
            for pm_idx in range(self.pmNumber):
                # محاسبه فرومون و هیوریستیک
                pheromone = self.pheromone_matrix[vm_idx, pm_idx] ** self.alpha
                # هیوریستیک: عکس بار سرور (سرور خالی جذاب‌تر است)
                if pm_load[pm_idx] < self.pm_capacity[pm_idx]:
                    heuristic = (1.0 / (1.0 + pm_load[pm_idx])) ** self.beta
                else:
                    heuristic = 0.0 # سرور پر شده، جذابیت صفر
                
                probabilities.append(pheromone * heuristic)
            
            # انتخاب PM بر اساس توزیع احتمال
            total_prob = sum(probabilities)
            if total_prob > 1e-9:
                probs = [p / total_prob for p in probabilities]
                chosen_pm = np.random.choice(self.pmNumber, p=probs)
            else:
                # اگر همه احتمالات صفر بودند (مثلاً همه سرورها پر شده‌اند)
                chosen_pm = random.randint(0, self.pmNumber - 1)
            
            # اعمال قید سخت C2
            if pm_load[chosen_pm] >= self.pm_capacity[chosen_pm]:
                chosen_pm = self._pick_pm(pm_load)
            else:
                pm_load[chosen_pm] += 1
                
            vm_allocation.append(chosen_pm)

        # تولید تصادفی سایر اجزای کروموزوم
        vm_type_allocation = [random.randint(0, max(0, self.vm_template_len - 1)) for _ in range(self.vmNumber)]
        block_allocation = [random.randint(0, max(0, self.vmNumber - 1)) for _ in range(self.blockNumber)]
        
        return {
            'vm_customer': list(self._vm_customer_template),
            'vm': vm_allocation, 
            'vmtype': vm_type_allocation,
            'block_customer': list(self._block_customer_template),
            'block_chunk': list(self._block_chunk_template),
            'block': block_allocation,
        }

    # =================== به‌روزرسانی فرومون ===================
    def _update_pheromone(self, archive: List[Dict[str, Any]]) -> None:
        """به‌روزرسانی ماتریس فرومون بر اساس راه‌حل‌های موجود در آرشیو."""
        # ۱. تبخیر فرومون
        self.pheromone_matrix *= (1.0 - self.rho)
        
        # ۲. افزودن فرومون توسط اعضای آرشیو (Elitist ACO)
        # تنها چند راه‌حل برتر فرومون می‌ریزند تا همگرایی بهتر شود
        num_elite = max(1, len(archive) // 2)
        elite_solutions = random.sample(archive, min(num_elite, len(archive)))
        
        for sol in elite_solutions:
            vm_alloc = sol['solution']['vm']
            # مقدار فرومون برای ریختن (می‌تواند ثابت یا بر اساس کیفیت باشد)
            pheromone_amount = self.q
            
            for vm_idx, pm_idx in enumerate(vm_alloc):
                self.pheromone_matrix[vm_idx, pm_idx] += pheromone_amount

    # =================== حلقه اصلی بهینه‌سازی ===================
    def optimize(self) -> Dict[str, Any]:
        logger.info("Starting MOACO optimization (4-objective).")
        start_time = time.time()
        
        external_archive: List[Dict[str, Any]] = []
        convergence_history: List[float] = []

        for iteration in range(self.max_iterations):
            solutions_in_iteration: List[Dict[str, List[int]]] = []
            fitness_values_in_iteration: List[Dict[str, Any]] = []

            # هر مورچه یک راه‌حل می‌سازد
            for _ in range(self.colony_size):
                solution = self._construct_solution()
                fitness = self._flatten_eval(calculate_fitness(self.system, solution))
                
                solutions_in_iteration.append(solution)
                fitness_values_in_iteration.append(fitness)
                
                # اضافه کردن به آرشیو
                external_archive = self._update_archive(external_archive, [{'solution': solution, 'objectives': fitness, 'diagnostics': fitness.get('diagnostics', {})}])

            # به‌روزرسانی فرومون بر اساس آرشیو فعلی
            self._update_pheromone(external_archive)
            
            # ثبت بهترین سود در این تکرار
            best_profit = max((sol['objectives'].get('profit', 0) for sol in external_archive), default=0.0)
            convergence_history.append(best_profit)
            
            if iteration % 10 == 0:
                logger.info(f"[Iter {iteration}] Archive size={len(external_archive)}, best_profit={best_profit:.4f}")

        execution_time = time.time() - start_time
        
        # استخراج جبهه پارتو نهایی
        pareto_front = []
        for sol in external_archive:
            obj = sol['objectives']
            pareto_front.append({
                'solution': sol['solution'],
                'objectives': {
                    'profit': float(obj.get('profit', 0.0)),
                    'energy': float(obj.get('energy', 0.0)),
                    'slav': float(obj.get('slav', 0.0)),
                    'unavailability': float(obj.get('unavailability', 0.0)),
                },
                'diagnostics': sol.get('diagnostics', {}),
            })

        best_sol = max(pareto_front, key=lambda x: x['objectives']['profit']) if pareto_front else {}
        
        logger.info(
            f"MOACO finished in {execution_time:.2f}s | archive_size={len(pareto_front)} | "
            f"best: profit={best_sol.get('objectives', {}).get('profit', 0):.4f}"
        )

        return {
            'solution': best_sol.get('solution', {}),
            'fitness': best_sol.get('objectives', {}),
            'pareto_front': pareto_front,
            'convergence_history': convergence_history,
            'execution_time': execution_time,
            'iterations': self.max_iterations,
            'population_size': self.colony_size,
        }