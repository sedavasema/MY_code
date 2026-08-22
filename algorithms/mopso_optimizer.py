# -*- coding: utf-8 -*-
# algorithms/mopso_optimizer.py
"""
MOPSO (Multi-Objective Particle Swarm Optimization) برای VMP گسسته.
این الگوریتم یک آرشیو خارجی (External Archive) از جبهه پارتو نگه می‌دارد.
برای سازگاری با فضای گسسته، موقعیت‌ها با round() گرد شده و قید ظرفیت (C2) توسط BaseOptimizer اعمال می‌شود.
"""

from __future__ import annotations
import logging
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from fitness_calculator import calculate_fitness
from .nsga2_optimizer import NSGA2Optimizer

logger = logging.getLogger(__name__)

# جهت‌های بهینه‌سازی (مانند NSGA)
MIN_OBJECTIVES = ['energy', 'slav', 'unavailability']
MAX_OBJECTIVES = ['profit']
ALL_OBJECTIVES = MAX_OBJECTIVES + MIN_OBJECTIVES


class MOPSOOptimizer(NSGA2Optimizer):
    """
    الگوریتم MOPSO با مدیریت آرشیو پارتو و سرعت‌های گسسته‌سازی شده.
    از NSGA2Optimizer ارث می‌برد تا از قالب‌های کروموزوم و توابع پایه استفاده کند.
    """

    def __init__(self, system_model, **kwargs):
        super().__init__(system_model, **kwargs)
        config = kwargs.get("pso_cfg", {}) if isinstance(kwargs, dict) else {}
        
        self.swarm_size = int(config.get("swarm_size", 60))
        self.max_iterations = int(config.get("max_iterations", 120))
        self.w = float(config.get("inertia", 0.4))       
        self.c1 = float(config.get("c1", 2.0))           
        self.c2 = float(config.get("c2", 2.0))           
        self.archive_limit = int(config.get("archive_limit", 100)) 

        logger.info(f"MOPSO initialized: swarm_size={self.swarm_size}, max_iter={self.max_iterations}")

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

    def _select_guide_from_archive(self, archive: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not archive:
            return None
        return random.choice(archive)

    # =================== عملگرهای گسسته PSO ===================
    def _update_particle_position(self, current_pos: Dict[str, List[int]], velocity: Dict[str, List[float]], 
                                 pbest: Dict[str, List[int]], gbest: Dict[str, List[int]]) -> Tuple[Dict[str, List[int]], Dict[str, List[float]]]:
        """به‌روزرسانی سرعت و موقعیت ذره در فضای گسسته با رعایت قیود ظرفیت."""
        # حفظ بخش‌های ثابت کروموزوم
        new_pos = {
            'vm_customer': list(current_pos['vm_customer']),
            'vm': [], 
            'vmtype': [], 
            'block_customer': list(current_pos['block_customer']),
            'block_chunk': list(current_pos['block_chunk']),
            'block': []
        }
        pm_load = [0] * self.pmNumber # برای رعایت قید C2

        # ۱. به‌روزرسانی تخصیص VM
        for i in range(self.vmNumber):
            r1, r2 = random.random(), random.random()
            
            inertia = self.w * velocity['vm'][i]
            cognitive = self.c1 * r1 * (pbest['vm'][i] - current_pos['vm'][i])
            social = self.c2 * r2 * (gbest['vm'][i] - current_pos['vm'][i])
            new_vel = inertia + cognitive + social
            
            new_pm = round(current_pos['vm'][i] + new_vel)
            new_pm = max(0, min(self.pmNumber - 1, new_pm))
            
            # اعمال قید سخت C2
            if pm_load[new_pm] >= self.pm_capacity[new_pm]:
                new_pm = self._pick_pm(pm_load)
            else:
                pm_load[new_pm] += 1
                
            new_pos['vm'].append(new_pm)
            velocity['vm'][i] = new_vel

        # ۲. به‌روزرسانی نوع VM
        for i in range(self.vmNumber):
            r1, r2 = random.random(), random.random()
            inertia = self.w * velocity['vmtype'][i]
            cognitive = self.c1 * r1 * (pbest['vmtype'][i] - current_pos['vmtype'][i])
            social = self.c2 * r2 * (gbest['vmtype'][i] - current_pos['vmtype'][i])
            new_vel = inertia + cognitive + social
            
            new_type = round(current_pos['vmtype'][i] + new_vel)
            new_type = max(0, min(self.vm_template_len - 1, new_type))
            
            new_pos['vmtype'].append(new_type)
            velocity['vmtype'][i] = new_vel

        # ۳. به‌روزرسانی بلاک‌ها (با احتمال جهش)
        block_allocation = list(current_pos['block'])
        for i in range(self.blockNumber):
            if random.random() < 0.1:
                block_allocation[i] = random.randint(0, self.vmNumber - 1)
        new_pos['block'] = block_allocation

        return new_pos, velocity

    # =================== حلقه اصلی بهینه‌سازی ===================
    def optimize(self) -> Dict[str, Any]:
        logger.info("Starting MOPSO optimization (4-objective).")
        start_time = time.time()
        
        particles = []
        velocities = []
        pbests = []
        pbest_fitnesses = []
        
        external_archive: List[Dict[str, Any]] = []

        for _ in range(self.swarm_size):
            # استفاده از تابع سازنده NSGA که ساختار مسطح برمی‌گرداند
            flat = self._generate_random_solution()
            fitness = self._flatten_eval(calculate_fitness(self.system, flat))
            
            particles.append(flat)
            pbests.append(flat)
            pbest_fitnesses.append(fitness)
            
            velocities.append({
                'vm': [0.0] * self.vmNumber,
                'vmtype': [0.0] * self.vmNumber,
                'block': [0.0] * self.blockNumber
            })
            
            external_archive = self._update_archive(external_archive, [{'solution': flat, 'objectives': fitness, 'diagnostics': fitness.get('diagnostics', {})}])

        convergence_history: List[float] = []
        
        for iteration in range(self.max_iterations):
            current_w = self.w * (1 - iteration / self.max_iterations)
            
            for i in range(self.swarm_size):
                gbest_sol = self._select_guide_from_archive(external_archive)
                if not gbest_sol:
                    gbest_flat = pbests[i]
                else:
                    gbest_flat = gbest_sol['solution']
                
                pbest_flat = pbests[i]
                current_flat = particles[i]
                
                new_pos, velocities[i] = self._update_particle_position(
                    current_flat, velocities[i], pbest_flat, gbest_flat
                )
                
                new_fitness = self._flatten_eval(calculate_fitness(self.system, new_pos))
                
                if self._dominates(new_fitness, pbest_fitnesses[i]):
                    pbests[i] = new_pos
                    pbest_fitnesses[i] = new_fitness
                elif self._dominates(pbest_fitnesses[i], new_fitness):
                    pass
                else:
                    if random.random() < 0.5:
                        pbests[i] = new_pos
                        pbest_fitnesses[i] = new_fitness

                particles[i] = new_pos
                external_archive = self._update_archive(external_archive, [{'solution': new_pos, 'objectives': new_fitness, 'diagnostics': new_fitness.get('diagnostics', {})}])

            best_profit = max((sol['objectives'].get('profit', 0) for sol in external_archive), default=0.0)
            convergence_history.append(best_profit)
            
            if iteration % 10 == 0:
                logger.info(f"[Iter {iteration}] Archive size={len(external_archive)}, best_profit={best_profit:.4f}")

        execution_time = time.time() - start_time
        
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
            f"MOPSO finished in {execution_time:.2f}s | archive_size={len(pareto_front)} | "
            f"best: profit={best_sol.get('objectives', {}).get('profit', 0):.4f}"
        )

        return {
            'solution': best_sol.get('solution', {}),
            'fitness': best_sol.get('objectives', {}),
            'pareto_front': pareto_front,
            'convergence_history': convergence_history,
            'execution_time': execution_time,
            'iterations': self.max_iterations,
            'population_size': self.swarm_size,
        }