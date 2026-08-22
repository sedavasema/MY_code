# -*- coding: utf-8 -*-
# plot_results.py
"""
اسکریپت رسم نمودارهای میله‌ای برای مقایسه الگوریتم‌ها.
این اسکریپت فایل‌های result_*.json را می‌خواند و ۴ نمودار برای سود، انرژی، SLAV و در‌دسترس‌نبودن رسم می‌کند.
"""

import json
import os
import glob
import matplotlib.pyplot as plt
import numpy as np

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

def main():
    print("="*50)
    print("Plotting Comparison Charts")
    print("="*50)
    
    latest_dir = find_latest_results_dir()
    if not latest_dir:
        print("Error: No results directory found in experiments/experiment_results")
        return
        
    print(f"[INFO] Reading results from: {latest_dir}")
    
    algos = ["nsga2", "nsga3", "mopso", "moaco"]
    metrics = {'profit': [], 'energy': [], 'slav': [], 'unavailability': []}
    valid_algos = []
    
    for algo in algos:
        file_path = os.path.join(latest_dir, f"result_{algo}.json")
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # خواندن بهترین راه‌حل (Best Fitness)
            fit = data.get('fitness', {})
            
            # اگر fitness خالی بود، از بهترین عضو جبهه پارتو استفاده کن
            if not fit and 'pareto_front' in data and data['pareto_front']:
                best_sol = max(data['pareto_front'], key=lambda x: x['objectives'].get('profit', 0))
                fit = best_sol['objectives']
            
            valid_algos.append(algo.upper())
            metrics['profit'].append(fit.get('profit', 0))
            metrics['energy'].append(fit.get('energy', 0))
            metrics['slav'].append(fit.get('slav', 0))
            metrics['unavailability'].append(fit.get('unavailability', 0))
        else:
            print(f"[Warning] File not found for {algo}")
            
    if not valid_algos:
        print("Error: No valid data to plot.")
        return
        
    x = np.arange(len(valid_algos))
    width = 0.5
    
    # ساخت یک фигور با ۴ زیرنمودار (Subplot)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Comparison of Optimization Algorithms (4-Objective VMP)', fontsize=16, fontweight='bold')
    
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
    
    # ۱. نمودار سود (Profit)
    axs[0, 0].bar(x, metrics['profit'], width, color=colors)
    axs[0, 0].set_title('Best Profit (Max)', fontsize=12)
    axs[0, 0].set_xticks(x)
    axs[0, 0].set_xticklabels(valid_algos)
    axs[0, 0].set_ylabel('Profit ($)')
    # اضافه کردن مقادیر بالای ستون‌ها
    for i, v in enumerate(metrics['profit']):
        axs[0, 0].text(i, v + (max(metrics['profit'])*0.01), f"{v/1e6:.2f}M", ha='center', fontsize=10)

    # ۲. نمودار انرژی (Energy)
    axs[0, 1].bar(x, metrics['energy'], width, color=colors)
    axs[0, 1].set_title('Total Energy Consumption (Min)', fontsize=12)
    axs[0, 1].set_xticks(x)
    axs[0, 1].set_xticklabels(valid_algos)
    axs[0, 1].set_ylabel('Energy (Watts)')
    for i, v in enumerate(metrics['energy']):
        axs[0, 1].text(i, v + (max(metrics['energy'])*0.01), f"{v:.0f}", ha='center', fontsize=10)

    # ۳. نمودار نقض SLA (SLAV)
    axs[1, 0].bar(x, metrics['slav'], width, color=colors)
    axs[1, 0].set_title('SLA Violation (Min)', fontsize=12)
    axs[1, 0].set_xticks(x)
    axs[1, 0].set_xticklabels(valid_algos)
    axs[1, 0].set_ylabel('SLAV (0 to 1)')
    for i, v in enumerate(metrics['slav']):
        axs[1, 0].text(i, v + (max(metrics['slav'])*0.01), f"{v:.4f}", ha='center', fontsize=10)

    # ۴. نمودار در‌دسترس‌نبودن (Unavailability)
    axs[1, 1].bar(x, metrics['unavailability'], width, color=colors)
    axs[1, 1].set_title('Data Unavailability (Min)', fontsize=12)
    axs[1, 1].set_xticks(x)
    axs[1, 1].set_xticklabels(valid_algos)
    axs[1, 1].set_ylabel('Unavailability')
    for i, v in enumerate(metrics['unavailability']):
        axs[1, 1].text(i, v + (max(metrics['unavailability'])*0.01), f"{v:.4f}", ha='center', fontsize=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # ذخیره تصویر در همان پوشه نتایج
    save_path = os.path.join(latest_dir, "comparison_charts.png")
    plt.savefig(save_path, dpi=300)
    
    print(f"\n[OK ] Charts saved successfully to: {save_path}")
    print("You can now use this image in your thesis/paper.")

if __name__ == "__main__":
    main()