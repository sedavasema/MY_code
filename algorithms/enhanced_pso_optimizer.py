# -*- coding: utf-8 -*-
# algorithms/enhanced_pso_optimizer.py
from __future__ import annotations
import logging
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from fitness_calculator import calculate_fitness
from .base_optimizer import BaseOptimizer

logger = logging.getLogger(__name__)


class EnhancedPSO(BaseOptimizer):
    """
    الگوریتم بهینه‌سازی ازدحام ذرات (PSO) برای تخصیص ماشین‌های مجازی.
    این پیاده‌سازی از یک رویکرد استاندارد برای به‌روزرسانی سرعت و موقعیت ذرات در یک فضای جستجوی گسسته استفاده می‌کند.
    """

    def __init__(self, system_model, **kwargs):
        """
        مقداردهی اولیه الگوریتم PSO با پارامترهای قابل تنظیم.

        Args:
            system_model: مدل سیستم ابری که از BaseOptimizer به ارث می‌رسد.
            **kwargs: پارامترهای خاص الگوریتم PSO.
        """
        super().__init__(system_model, **kwargs)

        # بارگذاری پارامترهای PSO از kwargs با مقادیر پیش‌فرض امن
        config = kwargs.get("pso_cfg", {}) if isinstance(kwargs, dict) else {}
        self.population_size = int(config.get("swarm_size", 60))  # اندازه swarm
        self.max_iterations = int(config.get("max_iterations", 200))
        self.w = float(config.get("inertia", 0.72))  # وزن اینرسی
        self.c1 = float(config.get("c1", 1.35))     # ضریب یادگیری شخصی (cognitive)
        self.c2 = float(config.get("c2", 1.35))     # ضریب یادگیری اجتماعی (social)

        # وضعیت داخلی الگوریتم
        self.particles: List[Dict[str, List[int]]] = []
        self.velocities: List[Dict[str, List[float]]] = []
        self.pbest_positions: List[Dict[str, List[int]]] = []
        self.pbest_fitnesses: List[Dict[str, Any]] = []
        self.gbest_position: Dict[str, List[int]] = {}
        self.gbest_fitness: Dict[str, Any] = {'fitness': float('inf')}

        logger.info(f"Enhanced PSO initialized: population_size={self.population_size}, max_iterations={self.max_iterations}")

    # ---------- متدهای کمکی ----------
    def _generate_random_solution(self) -> Dict[str, List[int]]:
        """یک راه‌حل تصادفی و معتبر برای مسئله تولید می‌کند."""
        vm_allocation = [random.randint(0, self.pmNumber - 1) for _ in range(self.vmNumber)]
        vm_type_allocation = [random.randint(0, max(0, len(self.system.vmTemplate) - 1)) for _ in range(self.vmNumber)]
        block_allocation = [random.randint(0, max(0, self.vmNumber - 1)) for _ in range(self.blockNumber)]
        return {'vm': vm_allocation, 'vmtype': vm_type_allocation, 'block': block_allocation}

    def _generate_random_velocity(self) -> Dict[str, List[float]]:
        """یک بردار سرعت تصادفی برای یک ذره تولید می‌کند."""
        return {
            'vm': [random.uniform(-1, 1) for _ in range(self.vmNumber)],
            'vmtype': [random.uniform(-1, 1) for _ in range(self.vmNumber)],
            'block': [random.uniform(-1, 1) for _ in range(self.blockNumber)]
        }

    # ---------- منطق اصلی PSO ----------
    def initialize_swarm(self) -> None:
        """ذرات، سرعت‌ها و بهترین موقعیت‌های اولیه را مقداردهی می‌کند."""
        self.particles = []
        self.velocities = []
        self.pbest_positions = []
        self.pbest_fitnesses = []

        for _ in range(self.population_size):
            particle = self._generate_random_solution()
            velocity = self._generate_random_velocity()
            fitness = self.evaluate_fitness(particle)

            self.particles.append(particle)
            self.velocities.append(velocity)
            self.pbest_positions.append(particle.copy())
            self.pbest_fitnesses.append(fitness)

            # به‌روزرسانی بهترین راه‌حل کلی (gbest)
            if fitness['fitness'] < self.gbest_fitness['fitness']:
                self.gbest_position = particle.copy()
                self.gbest_fitness = fitness

    def update_particles(self) -> None:
        """
        برای هر ذره، سرعت و موقعیت آن را بر اساس معادلات PSO به‌روز می‌کند.
        v(t+1) = w*v(t) + c1*r1*(pbest - x(t)) + c2*r2*(gbest - x(t))
        x(t+1) = x(t) + v(t+1)
        """
        for i in range(self.population_size):
            current_particle = self.particles[i]
            current_velocity = self.velocities[i]
            pbest_pos = self.pbest_positions[i]

            # به‌روزرسانی سرعت
            for key in current_velocity:  # 'vm', 'vmtype', 'block'
                for j in range(len(current_velocity[key])):
                    r1, r2 = random.random(), random.random()
                    
                    # بخش‌های معادله سرعت
                    inertia_part = self.w * current_velocity[key][j]
                    cognitive_part = self.c1 * r1 * (pbest_pos[key][j] - current_particle[key][j])
                    social_part = self.c2 * r2 * (self.gbest_position[key][j] - current_particle[key][j])
                    
                    current_velocity[key][j] = inertia_part + cognitive_part + social_part

            # به‌روزرسانی موقعیت
            for key in current_particle:
                for j in range(len(current_particle[key])):
                    # موقعیت جدید = موقعیت فعلی + سرعت جدید
                    new_value = current_particle[key][j] + current_velocity[key][j]
                    
                    # نگاشت به فضای گسسته و اعمال محدودیت‌های مرزی
                    if key == 'vm':
                        new_value = round(new_value)
                        new_value = max(0, min(self.pmNumber - 1, new_value))
                    elif key == 'vmtype':
                        new_value = round(new_value)
                        new_value = max(0, min(len(self.system.vmTemplate) - 1, new_value))
                    elif key == 'block':
                        new_value = round(new_value)
                        new_value = max(0, min(self.vmNumber - 1, new_value))
                    
                    current_particle[key][j] = int(new_value)

            # ارزیابی ذره به‌روز شده
            new_fitness = self.evaluate_fitness(current_particle)

            # به‌روزرسانی بهترین موقعیت شخصی (pbest)
            if new_fitness['fitness'] < self.pbest_fitnesses[i]['fitness']:
                self.pbest_positions[i] = current_particle.copy()
                self.pbest_fitnesses[i] = new_fitness

                # به‌روزرسانی بهترین موقعیت کلی (gbest)
                if new_fitness['fitness'] < self.gbest_fitness['fitness']:
                    self.gbest_position = current_particle.copy()
                    self.gbest_fitness = new_fitness

    # ---------- حلقه اصلی بهینه‌سازی ----------
    def optimize(self) -> Dict[str, Any]:
        """متد اصلی برای اجرای فرآیند بهینه‌سازی PSO."""
        logger.info("Starting Enhanced PSO optimization.")
        start_time = time.time()

        self.initialize_swarm()
        convergence_history: List[float] = [self.gbest_fitness['fitness']]

        for current_iteration in range(self.max_iterations):
            self.update_particles()
            convergence_history.append(self.gbest_fitness['fitness'])

            if current_iteration % 10 == 0:
                logger.info(f"[Iter {current_iteration}] Best fitness so far: {self.gbest_fitness['fitness']:.6f}")

        execution_time = time.time() - start_time

        logger.info(f"PSO optimization finished in {execution_time:.2f}s, best fitness={self.gbest_fitness['fitness']:.6f}")

        return {
            'solution': self.gbest_position,
            'fitness': self.gbest_fitness,
            'convergence_history': convergence_history,
            'execution_time': execution_time,
            'iterations': self.max_iterations,
            'population_size': self.population_size,
            'profit_total': self.gbest_fitness.get('profit_total', 0),
            'energy_cost_total': self.gbest_fitness.get('energy_cost_total', 0),
            'sla': self.gbest_fitness.get('sla', 0),
            'total_cost': self.gbest_fitness.get('total_cost', 0),
            'carbon_footprint': self.gbest_fitness.get('carbon_footprint', 0),
            'resource_efficiency': self.gbest_fitness.get('resource_efficiency', 0),
            'load_balancing': self.gbest_fitness.get('load_balancing', 0),
            'sustainability_score': self.gbest_fitness.get('sustainability_score', 0)
        }