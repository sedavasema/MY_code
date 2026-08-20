# -*- coding: utf-8 -*-
# algorithms/aco_optimizer.py
from __future__ import annotations
import logging
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from fitness_calculator import calculate_fitness
from .base_optimizer import BaseOptimizer

logger = logging.getLogger(__name__)


class AdvancedACO(BaseOptimizer):
    """
    الگوریتم بهینه‌سازی کلونی مورچه (ACO) برای تخصیص ماشین‌های مجازی.
    این پیاده‌سازی از یک ماتریس فرومون برای یادگیری مسیرهای خوب (تخصیص VM به PM) استفاده می‌کند.
    """

    def __init__(self, system_model, **kwargs):
        """
        مقداردهی اولیه الگوریتم ACO با پارامترهای قابل تنظیم.

        Args:
            system_model: مدل سیستم ابری که از BaseOptimizer به ارث می‌رسد.
            **kwargs: پارامترهای خاص الگوریتم ACO.
        """
        super().__init__(system_model, **kwargs)

        # بارگذاری پارامترهای ACO از kwargs با مقادیر پیش‌فرض امن
        config = kwargs.get("aco_cfg", {}) if isinstance(kwargs, dict) else {}
        self.colony_size = int(config.get("ants", 50))  # تعداد مورچه‌ها
        self.max_iterations = int(config.get("max_iterations", 150))
        self.alpha = float(config.get("alpha", 1.0))  # وزن فرومون
        self.beta = float(config.get("beta", 3.0))    # وزن اطلاعات ابتکاری (بار PM)
        self.rho = float(config.get("rho", 0.5))      # نرخ تبخیر فرومون
        self.q = float(config.get("q", 1.0))          # ضریب deposited فرومون

        # ماتریس فرومون: [vm_index, pm_index]
        self.pheromone_matrix = np.ones((self.vmNumber, self.pmNumber)) * 0.1

        logger.info(f"Advanced ACO initialized: colony_size={self.colony_size}, max_iterations={self.max_iterations}")

    # ---------- منطق ساخت راه‌حل ----------
    def _calculate_heuristic_desirability(self, pm_idx: int, current_vm_allocation: List[int]) -> float:
        """
        اطلاعات ابتکاری برای انتخاب یک PM محاسبه می‌کند.
        PMهایی که بار کمتری دارند، جذابیت بیشتری دارند.

        Args:
            pm_idx: اندیس فیزیکی سروری که در حال ارزیابی است.
            current_vm_allocation: لیست تخصیص‌های VM تا این لحظه (راه‌حل در حال ساخت).

        Returns:
            مقدار جذابیت ابتکاری (هرچه بیشتر، بهتر).
        """
        # تعداد VMهایی که در حال حاضر به این PM تخصیص داده شده‌اند
        current_load = current_vm_allocation.count(pm_idx)
        
        # جذابیت برعکس بار است. 1/(1+load) از تقسیم بر صفر جلوگیری می‌کند.
        # می‌توان از توابع پیچیده‌تر نیز استفاده کرد.
        desirability = 1.0 / (1.0 + current_load)
        return desirability

    def construct_solution(self) -> Dict[str, List[int]]:
        """
        یک مورچه یک راه‌حل کامل را با استفاده از ماتریس فرومون و اطلاعات ابتکاری می‌سازد.
        """
        vm_allocation = []

        for vm_idx in range(self.vmNumber):
            probabilities = []
            heuristic_values = []

            for pm_idx in range(self.pmNumber):
                # محاسبه مقدار فرومون و اطلاعات ابتکاری
                pheromone = self.pheromone_matrix[vm_idx, pm_idx] ** self.alpha
                heuristic = self._calculate_heuristic_desirability(pm_idx, vm_allocation) ** self.beta
                
                probabilities.append(pheromone * heuristic)
                heuristic_values.append(heuristic)

            # نرمال‌سازی احتمالات برای انتخاب صحیح
            total_probability = sum(probabilities)
            if total_probability > 1e-9:  # جلوگیری از تقسیم بر صفر
                probabilities = [p / total_probability for p in probabilities]
            else:
                # اگر همه احتمالات صفر بود، یکنواخت انتخاب کن
                probabilities = [1.0 / self.pmNumber] * self.pmNumber
            
            # انتخاب PM بر اساس توزیع احتمال
            chosen_pm_idx = np.random.choice(self.pmNumber, p=probabilities)
            vm_allocation.append(chosen_pm_idx)

        # تولید سایر اجزای راه‌حل (تصادفی، زیرا ACO فقط روی تخصیص VM تمرکز دارد)
        vm_type_allocation = [random.randint(0, max(0, len(self.system.vmTemplate) - 1)) for _ in range(self.vmNumber)]
        block_allocation = [random.randint(0, max(0, self.vmNumber - 1)) for _ in range(self.blockNumber)]

        return {
            'vm': vm_allocation,
            'vmtype': vm_type_allocation,
            'block': block_allocation
        }

    # ---------- به‌روزرسانی فرومون ----------
    def update_pheromone(self, solutions: List[Dict[str, List[int]]], fitness_values: List[Dict[str, Any]]) -> None:
        """
        ماتریس فرومون را بر اساس کیفیت راه‌حل‌های تولید شده در این تکرار به‌روز می‌کند.
        این شامل تبخیر و سپس افزودن فرومون جدید است.
        """
        # 1. تبخیر فرومون (evaporation)
        self.pheromone_matrix *= (1.0 - self.rho)

        # 2. افزودن فرومون جدید توسط مورچه‌ها (deposit)
        # فقط بهترین مورچه‌ها فرومون اضافه می‌کنند تا همگرایی بهتر شود
        # راه‌حل‌ها را بر اساس fitness مرتب کن (کمترین بهتر است)
        sorted_indices = sorted(range(len(fitness_values)), key=lambda i: fitness_values[i]['fitness'])
        
        # بهتر است فقط چند مورچه برتر فرومون اضافه کنند (Elitist ACO)
        num_elite_ants = max(1, self.colony_size // 2)
        for i in range(num_elite_ants):
            ant_idx = sorted_indices[i]
            solution = solutions[ant_idx]
            fitness = fitness_values[ant_idx]

            # مقدار فرومون برای افزودن (راه‌حل‌های بهتر فرومون بیشتری اضافه می‌کنند)
            # از 1+fitness برای جلوگیری از تقسیم بر صفر استفاده می‌کنیم
            pheromone_amount = self.q / (1.0 + fitness['fitness'])
            
            # افزودن فرومون به تمام یال‌های استفاده شده در این راه‌حل
            for vm_idx, pm_idx in enumerate(solution['vm']):
                self.pheromone_matrix[vm_idx, pm_idx] += pheromone_amount

    # ---------- حلقه اصلی بهینه‌سازی ----------
    def optimize(self) -> Dict[str, Any]:
        """
        متد اصلی برای اجرای فرآیند بهینه‌سازی ACO.
        """
        logger.info("Starting Advanced ACO optimization.")
        start_time = time.time()
        
        convergence_history: List[float] = []
        best_solution: Optional[Dict[str, List[int]]] = None
        best_fitness: float = float('inf')

        for current_iteration in range(self.max_iterations):
            solutions_in_iteration: List[Dict[str, List[int]]] = []
            fitness_values_in_iteration: List[Dict[str, Any]] = []

            # هر مورچه یک راه‌حل می‌سازد
            for _ in range(self.colony_size):
                solution = self.construct_solution()
                fitness = self.evaluate_fitness(solution)
                
                solutions_in_iteration.append(solution)
                fitness_values_in_iteration.append(fitness)

                # به‌روزرسانی بهترین راه‌حل کلی تا به امروز
                if fitness['fitness'] < best_fitness:
                    best_fitness = fitness['fitness']
                    best_solution = solution.copy()

            # به‌روزرسانی ماتریس فرومون بر اساس راه‌حل‌های این تکرار
            self.update_pheromone(solutions_in_iteration, fitness_values_in_iteration)
            
            convergence_history.append(best_fitness)
            
            if current_iteration % 10 == 0:
                logger.info(f"[Iter {current_iteration}] Best fitness so far: {best_fitness:.6f}")

        execution_time = time.time() - start_time
        
        # ارزیابی نهایی بهترین راه‌حل پیدا شده
        final_fitness = self.evaluate_fitness(best_solution) if best_solution else {'fitness': float('inf')}

        logger.info(f"ACO optimization finished in {execution_time:.2f}s, best fitness={final_fitness['fitness']:.6f}")

        return {
            'solution': best_solution,
            'fitness': final_fitness,
            'convergence_history': convergence_history,
            'execution_time': execution_time,
            'iterations': self.max_iterations,
            'colony_size': self.colony_size,
            'profit_total': final_fitness.get('profit_total', 0),
            'energy_cost_total': final_fitness.get('energy_cost_total', 0),
            'sla': final_fitness.get('sla', 0),
            'total_cost': final_fitness.get('total_cost', 0),
            'carbon_footprint': final_fitness.get('carbon_footprint', 0),
            'resource_efficiency': final_fitness.get('resource_efficiency', 0),
            'load_balancing': final_fitness.get('load_balancing', 0),
            'sustainability_score': final_fitness.get('sustainability_score', 0)
        }