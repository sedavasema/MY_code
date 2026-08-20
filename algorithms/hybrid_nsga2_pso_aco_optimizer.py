# -*- coding: utf-8 -*-
"""
Hybrid NSGA-II + PSO + ACO (نسخه‌ی بهینه شده و ماژولار)
- ساختار کد برای خوانایی و نگهداری بهبود یافته است.
- پایداری الگوریتم با محدودکننده سرعت PSO و بررسی‌های ایمنی ACO افزایش یافته است.
- منطق‌های تکراری به BaseOptimizer منتقل شده‌اند.
"""

from __future__ import annotations
import logging
import math
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from fitness_calculator import calculate_fitness
from .base_optimizer import BaseOptimizer

logger = logging.getLogger(__name__)

class HybridNSGA2_PSO_ACO(BaseOptimizer):
    """
    چرخه‌ی هیبرید:
      1) Warm-up (Napm Proxy): ارزیابی سریع همه، ارزیابی دقیق برای Top-K
      2) حرکت PSO روی بخشی از جمعیت (Exploitation)
      3) سازندگی ACO برای بخشی از جمعیت (Exploration)
      4) انتخاب NSGA-II (Multi-objective Selection)
    """

    # --- پیش‌فرض‌های قابل تنظیم ---
    POP_SIZE: int = 80
    MAX_GENS: int = 120
    NAPM_PHASE_RATIO: float = 0.35
    NAPM_TOPK_RATIO: float = 0.50
    NAPM_RANDOM_KEEP: int = 2
    PSO_RATIO: float = 0.40
    PSO_INERTIA: float = 0.72
    PSO_C1: float = 1.35
    PSO_C2: float = 1.35
    PSO_MAX_VELOCITY_FACTOR: float = 0.25 # ضریب محدودکننده سرعت
    ACO_RATIO: float = 0.40
    ACO_ALPHA: float = 1.0
    ACO_BETA: float = 3.0
    ACO_RHO: float = 0.5
    CROSSOVER_RATE: float = 0.9
    MUT_RATE_VM: float = 0.10
    MUT_RATE_VMTYPE: float = 0.05
    MUT_RATE_BLOCK: float = 0.08

    def __init__(self, system_model, **kwargs):
        super().__init__(system_model, **kwargs)
        self._load_config(kwargs)
        self._initialize_state()
        logger.info("Hybrid NSGA2+PSO+ACO initialized.")

    def _load_config(self, kwargs: Dict[str, Any]):
        """بارگذاری و ادغام تنظیمات از kwargs."""
        hybrid_cfg = kwargs.get("hybrid_cfg", {})
        nsga2_cfg = kwargs.get("nsga2_cfg", {})

        self.population_size = int(nsga2_cfg.get("population_size", hybrid_cfg.get("population_size", self.POP_SIZE)))
        self.max_generations = int(nsga2_cfg.get("max_generations", hybrid_cfg.get("max_generations", self.MAX_GENS)))
        
        self.NAPM_PHASE_RATIO = float(nsga2_cfg.get("napm_phase_ratio", hybrid_cfg.get("napm_phase_ratio", self.NAPM_PHASE_RATIO)))
        self.NAPM_TOPK_RATIO = float(nsga2_cfg.get("napm_topk_ratio", hybrid_cfg.get("napm_topk_ratio", self.NAPM_TOPK_RATIO)))
        self.NAPM_RANDOM_KEEP = int(nsga2_cfg.get("napm_random_keep", hybrid_cfg.get("napm_random_keep", self.NAPM_RANDOM_KEEP)))
        
        self.PSO_RATIO = float(hybrid_cfg.get("pso_ratio", self.PSO_RATIO))
        self.PSO_INERTIA = float(hybrid_cfg.get("inertia", self.PSO_INERTIA))
        self.PSO_C1 = float(hybrid_cfg.get("c1", self.PSO_C1))
        self.PSO_C2 = float(hybrid_cfg.get("c2", self.PSO_C2))
        
        self.ACO_RATIO = float(hybrid_cfg.get("aco_ratio", self.ACO_RATIO))
        self.ACO_ALPHA = float(hybrid_cfg.get("alpha", self.ACO_ALPHA))
        self.ACO_BETA = float(hybrid_cfg.get("beta", self.ACO_BETA))
        self.ACO_RHO = float(hybrid_cfg.get("rho", self.ACO_RHO))

    def _initialize_state(self):
        """مقداردهی اولیه متغیرهای حالت الگوریتم."""
        self.population: List[Dict[str, List[int]]] = []
        self.velocities: List[List[float]] = []
        self.pheromone_vm: np.ndarray = np.ones((self.vmNumber, max(1, self.pmNumber))) * 0.1
        self.max_velocity = max(1.0, self.pmNumber * self.PSO_MAX_VELOCITY_FACTOR)

    # --- متدهای اصلی چرخه بهینه‌سازی ---
    def optimize(self) -> Dict[str, Any]:
        """روش اصلی برای اجرای چرخه بهینه‌سازی هیبریدی."""
        logger.info("Starting Hybrid NSGA2+PSO+ACO optimization.")
        t0 = time.time()
        
        self._initialize_population()
        pbest, gbest = self._initialize_personal_best()
        convergence_history = []

        napm_gens = int(max(1, round(self.max_generations * self.NAPM_PHASE_RATIO)))
        topk = max(2, int(round(self.population_size * self.NAPM_TOPK_RATIO)))

        for gen in range(self.max_generations):
            is_warmup = gen < napm_gens
            fitness_values = self._evaluate_population(is_warmup, topk)
            
            pbest, gbest = self._update_best_solutions(pbest, gbest, fitness_values)
            self._perform_pso_update(pbest, gbest)
            self._perform_aco_construction_and_update(fitness_values)
            
            self.population = self._perform_nsga2_selection_and_variation(fitness_values)
            
            best_fitness = min(fitness_values, key=lambda x: x['fitness'])['fitness']
            convergence_history.append(float(best_fitness))
            
            if gen % 10 == 0:
                phase = "Warm-up" if is_warmup else "Main"
                logger.info(f"[Gen {gen}] ({phase}) best={best_fitness:.4f}, gbest={gbest[1]['fitness']:.4f}")

        final_solution, final_fitness = self._get_final_solution()
        elapsed = time.time() - t0
        logger.info(f"Hybrid optimization finished in {elapsed:.2f}s, best fitness={final_fitness['fitness']:.6f}")
        
        return self._format_results(final_solution, final_fitness, convergence_history, elapsed)

    # --- متدهای فازهای مختلف ---
    def _initialize_population(self) -> None:
        """مقداردهی اولیه جمعیت، سرعت‌ها و فرومون."""
        self.population = [self._random_solution() for _ in range(self.population_size)]
        self.velocities = [[0.0 for _ in range(self.vmNumber)] for _ in range(self.population_size)]
        self.pheromone_vm = np.ones((self.vmNumber, max(1, self.pmNumber))) * 0.1

    def _evaluate_population(self, is_warmup: bool, topk: int) -> List[Dict[str, Any]]:
        """ارزیابی جمعیت، با استفاده از ارزیابی کامل یا پراکسی."""
        if is_warmup:
            return self._evaluate_with_proxy(topk)
        return [self.evaluate_fitness(ind) for ind in self.population]

    def _evaluate_with_proxy(self, topk: int) -> List[Dict[str, Any]]:
        """ارزیابی سریع با پراکسی و ارزیابی کامل برای Top-K."""
        proxy_vals = [self._proxy_fitness(ind) for ind in self.population]
        ranked_idx = sorted(range(len(self.population)), key=lambda i: proxy_vals[i]['fitness'])
        
        keep_idx = ranked_idx[:topk]
        if len(self.population) > topk and self.NAPM_RANDOM_KEEP > 0:
            remaining = ranked_idx[topk:]
            keep_idx += random.sample(remaining, k=min(self.NAPM_RANDOM_KEEP, len(remaining)))
        
        full_vals = {i: self.evaluate_fitness(self.population[i]) for i in keep_idx}
        worst_possible = {'fitness': float('inf'), 'profit_total': 0, 'energy_cost_total': 1e9, 'sla': 1.0}
        
        return [full_vals.get(i, worst_possible) for i in range(len(self.population))]

    def _initialize_personal_best(self) -> Tuple[List[Dict[str, List[int]]], Tuple[Dict[str, List[int]], Dict[str, Any]]]:
        """مقداردهی اولیه بهترین‌های شخصی و کلی."""
        pbest = [dict(ind) for ind in self.population]
        pbest_fit = [self.evaluate_fitness(ind) for ind in pbest]
        gbest_idx = min(range(len(pbest_fit)), key=lambda i: pbest_fit[i]['fitness'])
        gbest = (pbest[gbest_idx], pbest_fit[gbest_idx])
        return list(zip(pbest, pbest_fit)), gbest

    def _update_best_solutions(self, pbest: List[Tuple], gbest: Tuple, fitness_values: List[Dict[str, Any]]) -> Tuple[List[Tuple], Tuple]:
        """به‌روزرسانی بهترین‌های شخصی و کلی."""
        new_pbest = []
        for i, (sol, fit) in enumerate(pbest):
            if fitness_values[i]['fitness'] < fit['fitness']:
                new_pbest.append((self.population[i].copy(), fitness_values[i]))
            else:
                new_pbest.append((sol, fit))
        
        gbest_idx = min(range(len(fitness_values)), key=lambda i: fitness_values[i]['fitness'])
        if fitness_values[gbest_idx]['fitness'] < gbest[1]['fitness']:
            gbest = (self.population[gbest_idx].copy(), fitness_values[gbest_idx])
            
        return new_pbest, gbest

    def _perform_pso_update(self, pbest: List[Tuple], gbest: Tuple):
        """انجام به‌روزرسانی PSO روی بخشی از جمعیت."""
        take = int(max(1, round(self.population_size * self.PSO_RATIO)))
        idxs = random.sample(range(self.population_size), take)
        gbest_vm = gbest[0].get('vm', [])

        for i in idxs:
            vm = self.population[i]['vm']
            vel = self.velocities[i]
            pbest_vm = pbest[i][0]['vm']

            for d in range(len(vm)):
                r1, r2 = random.random(), random.random()
                vel[d] = (self.PSO_INERTIA * vel[d] +
                          self.PSO_C1 * r1 * (pbest_vm[d] - vm[d]) +
                          self.PSO_C2 * r2 * (gbest_vm[d] - vm[d]))
                
                # محدود کردن سرعت برای جلوگیری از واگرایی
                vel[d] = np.clip(vel[d], -self.max_velocity, self.max_velocity)
                
                # به‌روزرسانی موقعیت
                vm[d] = int(round(vm[d] + vel[d]))
                vm[d] = max(0, min(self.pmNumber - 1, vm[d]))

    def _perform_aco_construction_and_update(self, fitness_values: List[Dict[str, Any]]):
        """ساخت راه‌حل‌های جدید با ACO و به‌روزرسانی فرومون."""
        new_individuals = self._aco_construct()
        self._aco_update_pheromone(fitness_values)
        
        # جایگزینی بهترین راه‌حل‌های ACO با اعضای تصادفی جمعیت
        k_new = min(len(new_individuals), self.population_size // 3)
        if k_new > 0:
            new_fits = [self._proxy_fitness(ind) for ind in new_individuals]
            top_new_idx = sorted(range(len(new_individuals)), key=lambda i: new_fits[i]['fitness'])[:k_new]
            for idx in top_new_idx:
                self.population[random.randrange(self.population_size)] = new_individuals[idx]

    def _perform_nsga2_selection_and_variation(self, fitness_values: List[Dict[str, Any]]) -> List[Dict[str, List[int]]]:
        """انجام انتخاب NSGA-II و تولید نسل بعد با عملگرهای ژنتیکی."""
        mating_pool = self.nsga2_selection(self.population, fitness_values)
        offspring = []
        while len(offspring) < self.population_size:
            p1, p2 = random.sample(mating_pool, 2)
            c1, c2 = self._crossover(p1, p2, rate=self.CROSSOVER_RATE)
            c1 = self._mutate(c1, pm_rate=self.MUT_RATE_VM, type_rate=self.MUT_RATE_VMTYPE, blk_rate=self.MUT_RATE_BLOCK)
            c2 = self._mutate(c2, pm_rate=self.MUT_RATE_VM, type_rate=self.MUT_RATE_VMTYPE, blk_rate=self.MUT_RATE_BLOCK)
            c1['_prev_vm_host'] = p1.get('vm')
            c2['_prev_vm_host'] = p2.get('vm')
            offspring.extend([c1, c2])
        return offspring[:self.population_size]

    # --- متدهای کمکی ACO ---
    def _aco_construct(self) -> List[Dict[str, List[int]]]:
        """ساخت راه‌حل‌های جدید با استفاده از مورچه‌ها."""
        ants = int(max(1, round(self.population_size * self.ACO_RATIO)))
        new_inds = []
        
        usage = np.zeros(self.pmNumber, dtype=float)
        for ind in self.population:
            for pm in ind['vm']:
                usage[pm] += 1.0
        eta = 1.0 / (1.0 + usage)
        
        tau = np.clip(self.pheromone_vm, 1e-6, 1e6)
        desirability = (tau ** self.ACO_ALPHA) * (eta ** self.ACO_BETA)
        
        # جلوگیری از تقسیم بر صفر
        prob_sum = desirability.sum(axis=1, keepdims=True)
        prob_sum[prob_sum == 0] = 1
        probabilities = desirability / prob_sum

        for _ in range(ants):
            vm = [int(np.random.choice(self.pmNumber, p=probabilities[v])) for v in range(self.vmNumber)]
            vmtype = [random.randint(0, max(0, len(self.system.vmTemplate) - 1)) for _ in range(self.vmNumber)]
            block = [random.randint(0, max(0, self.vmNumber - 1)) for _ in range(self.blockNumber)]
            new_inds.append({'vm': vm, 'vmtype': vmtype, 'block': block})
        return new_inds

    def _aco_update_pheromone(self, fitness_values: List[Dict[str, Any]]):
        """به‌روزرسانی ماتریس فرومون."""
        self.pheromone_vm *= (1.0 - self.ACO_RHO)
        k = max(2, self.population_size // 5)
        best_indices = sorted(range(len(self.population)), key=lambda i: fitness_values[i]['fitness'])[:k]
        for i in best_indices:
            vm = self.population[i]['vm']
            for v, pm in enumerate(vm):
                self.pheromone_vm[v, pm] += 1.0

    # --- متدهای کمکی پایه ---
    def _random_solution(self) -> Dict[str, List[int]]:
        vm = [random.randint(0, self.pmNumber - 1) for _ in range(self.vmNumber)]
        vmtype = [random.randint(0, max(0, len(self.system.vmTemplate) - 1)) for _ in range(self.vmNumber)]
        block = [random.randint(0, max(0, self.vmNumber - 1)) for _ in range(self.blockNumber)]
        return {'vm': vm, 'vmtype': vmtype, 'block': block}

    def _get_final_solution(self) -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
        """یافتن بهترین راه‌حل نهایی از جمعیت."""
        final_fit = [self.evaluate_fitness(ind) for ind in self.population]
        best_idx = min(range(len(final_fit)), key=lambda i: final_fit[i]['fitness'])
        return self.population[best_idx], final_fit[best_idx]

    def _format_results(self, solution: Dict[str, List[int]], fitness: Dict[str, Any], history: List[float], time_elapsed: float) -> Dict[str, Any]:
        """قالب‌بندی نتایج نهایی برای خروجی."""
        return {
            'solution': solution, 'fitness': fitness, 'convergence_history': history,
            'execution_time': time_elapsed, 'generations': self.max_generations,
            'population_size': self.population_size,
            'profit_total': fitness.get('profit_total', 0), 'energy_cost_total': fitness.get('energy_cost_total', 0),
            'sla': fitness.get('sla', 0), 'total_cost': fitness.get('total_cost', 0),
            'carbon_footprint': fitness.get('carbon_footprint', 0), 'resource_efficiency': fitness.get('resource_efficiency', 0),
            'load_balancing': fitness.get('load_balancing', 0), 'sustainability_score': fitness.get('sustainability_score', 0)
        }

    # --- متدهای به ارث برده شده از BaseOptimizer (که حذف شده‌اند) ---
    # dominates, fast_non_dominated_sort, calculate_crowding_distance, nsga2_selection,
    # _crossover, _mutate همگی از BaseOptimizer استفاده می‌شوند.
    # _proxy_fitness نیز به BaseOptimizer منتقل شده است.