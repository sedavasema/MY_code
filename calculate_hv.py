# -*- coding: utf-8 -*-
# calculate_hv.py
"""
اسکریپت محاسبه شاخص Hypervolume (HV) برای مقایسه الگوریتم‌ها.
این اسکریپت فایل‌های result_*.json را می‌خواند و جدول مقایسه نهایی را چاپ می‌کند.
"""

import json
import os
import glob
import numpy as np
from pymoo.indicators.hv import HV

# جهت‌های بهینه‌سازی
# profit: ماکزیمم (برای محاسبه HV آن را منفی می‌کنیم تا تبدیل به مینیمم شود)
# بقیه: مینیمم
OBJ_KEYS = ['profit', 'energy', 'slav', 'unavailability']

def find_latest_results_dir():
    """پیدا کردن آخرین پوشه زمان‌دار در experiments/experiment_results"""
    base_dir = os.path.join("experiments", "experiment_results")
    if not os.path.exists(base_dir):
        return None
    list_dirs = glob.glob(os.path.join(base_dir, "*"))
    if not list_dirs:
        return None
    latest_dir = max(list_dirs, key=os.path.getmtime)
    return latest_dir

def load_pareto_fronts(latest_dir):
    """خواندن فایل‌های JSON و استخراج جبهه پارتو"""
    algorithms = ["nsga2", "nsga3", "mopso", "moaco"]
    fronts_data = {}
    
    for algo in algorithms:
        file_path = os.path.join(latest_dir, f"result_{algo}.json")
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            pareto_front = data.get('pareto_front', [])
            if not pareto_front:
                fronts_data[algo] = np.array([])
                continue
                
            # استخراج اهداف
            objectives = []
            for sol in pareto_front:
                obj = sol.get('objectives', {})
                # profit ماکزیمم است، برای HV آن را منفی می‌کنیم
                profit = -float(obj.get('profit', 0.0))
                energy = float(obj.get('energy', 0.0))
                slav = float(obj.get('slav', 0.0))
                unav = float(obj.get('unavailability', 0.0))
                objectives.append([profit, energy, slav, unav])
                
            fronts_data[algo] = np.array(objectives)
        else:
            print(f"[Warning] File not found for {algo}: {file_path}")
            
    return fronts_data

def normalize_fronts(fronts_data):
    """نرمال‌سازی اهداف بین 0 و 1 برای محاسبه عادلانه HV"""
    # پیدا کردن مینیمم و ماکزیمم سراسری برای هر بُعد
    all_objs = []
    for algo, front in fronts_data.items():
        if len(front) > 0:
            all_objs.append(front)
            
    if not all_objs:
        return fronts_data, None
        
    all_objs = np.vstack(all_objs)
    mins = np.min(all_objs, axis=0)
    maxs = np.max(all_objs, axis=0)
    
    # جلوگیری از تقسیم بر صفر
    ranges = maxs - mins
    ranges[ranges == 0] = 1e-6
    
    normalized_fronts = {}
    for algo, front in fronts_data.items():
        if len(front) > 0:
            normalized_fronts[algo] = (front - mins) / ranges
        else:
            normalized_fronts[algo] = front
            
    # نقطه مرجع (Reference Point) برای HV نرمال‌شده
    ref_point = np.array([1.1, 1.1, 1.1, 1.1])
    
    return normalized_fronts, ref_point

def main():
    print("="*50)
    print("Hypervolume (HV) Calculation")
    print("="*50)
    
    latest_dir = find_latest_results_dir()
    if not latest_dir:
        print("Error: No results directory found in experiments/experiment_results")
        return
        
    print(f"[INFO] Analyzing results in: {latest_dir}")
    
    fronts_data = load_pareto_fronts(latest_dir)
    if not fronts_data:
        print("Error: No algorithm results found.")
        return
        
    norm_fronts, ref_point = normalize_fronts(fronts_data)
    
    # ساخت شاخص HV با نقطه مرجع
    hv_indicator = HV(ref_point=ref_point)
    
    print("\n" + "-"*50)
    print(f"{'Algorithm':<15} | {'Front Size':<12} | {'Hypervolume':<15}")
    print("-"*50)
    
    hv_results = {}
    
    for algo, front in norm_fronts.items():
        if len(front) > 0:
            hv_value = hv_indicator(front)
        else:
            hv_value = 0.0
            
        hv_results[algo] = hv_value
        print(f"{algo.upper():<15} | {len(front):<12} | {hv_value:<15.6f}")
        
    print("-"*50)
    
    # پیدا کردن برنده
    best_algo = max(hv_results, key=hv_results.get)
    print(f"\n[RESULT] Best Algorithm based on Hypervolume: {best_algo.upper()}")
    
    # ذخیره خروجی در فایل JSON
    output_path = os.path.join(latest_dir, "hv_comparison.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(hv_results, f, indent=4)
    print(f"[INFO] Results saved to: {output_path}")

if __name__ == "__main__":
    main()