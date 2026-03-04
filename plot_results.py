"""
Побудова графіків результатів лабораторної роботи.
Запуск: python plot_results.py
Потрібно: pip install matplotlib
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os

# ─── Дані з результатів ────────────────────────────────────────
workers = [1, 2, 4, 6, 8, 12]

SEQ = {
    "pi":     17.2495,
    "fact":   5.5837,
    "primes": 25.7099,
    "matrix": 0.8928,
    "io":     10.1512,
}

TIMES = {
    "pi_process":     [14.8131, 8.6371, 5.3245, 4.3053, 3.6967, 3.7213],
    "pi_thread":      [13.2945, 13.7442, 13.5435, 13.5067, 13.4087, 13.7347],

    "fact_process":   [5.7173, 3.5954, 2.3398, 1.9696, 1.7962, 1.8042],
    "fact_thread":    [5.5560, 5.5046, 5.4567, 5.4310, 5.4394, 5.5169],

    "primes_process": [26.5907, 16.2867, 9.9542, 7.2232, 6.3730, 5.5717],
    "primes_thread":  [26.4482, 26.5003, 26.0613, 26.1573, 25.7875, 25.7542],

    "matrix_thread":  [1.1315, 0.7366, 0.4163, 0.3793, 0.2963, 0.3420],

    "io_thread":      [0.1385, 0.1421, 0.1474, 0.1406, 0.1398, 0.1398],
}

def speedup(seq, times):
    return [seq / t for t in times]

COLORS = {
    "process": "#2E75B6",
    "thread":  "#E36C09",
    "seq":     "#70AD47",
    "ideal":   "#AAAAAA",
}

os.makedirs("charts", exist_ok=True)

# ─── Функції побудови ──────────────────────────────────────────

def plot_speedup(ax, title, seq, proc_times=None, thr_times=None):
    ideal = list(range(1, max(workers) + 1))
    ax.plot(workers, [w for w in workers], '--',
            color=COLORS["ideal"], linewidth=1, label='Ідеальне прискорення', zorder=1)
    if proc_times:
        ax.plot(workers, speedup(seq, proc_times), 'o-',
                color=COLORS["process"], linewidth=2, markersize=7, label='ProcessPool', zorder=3)
    if thr_times:
        ax.plot(workers, speedup(seq, thr_times), 's-',
                color=COLORS["thread"], linewidth=2, markersize=7, label='ThreadPool', zorder=3)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("Кількість workers")
    ax.set_ylabel("Прискорення (×)")
    ax.set_xticks(workers)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)


def plot_time(ax, title, seq, proc_times=None, thr_times=None):
    ax.axhline(y=seq, color=COLORS["seq"], linestyle='--',
               linewidth=1.5, label=f'Sequential ({seq:.2f} сек)')
    if proc_times:
        ax.plot(workers, proc_times, 'o-',
                color=COLORS["process"], linewidth=2, markersize=7, label='ProcessPool')
    if thr_times:
        ax.plot(workers, thr_times, 's-',
                color=COLORS["thread"], linewidth=2, markersize=7, label='ThreadPool')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("Кількість workers")
    ax.set_ylabel("Час виконання (сек)")
    ax.set_xticks(workers)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


# ─── 1. CPU-bound ──────────────────────────────────────────────

fig, axes = plt.subplots(3, 2, figsize=(14, 14))
fig.suptitle("CPU-bound задачі", fontsize=15, fontweight='bold', y=1.01)

plot_speedup(axes[0][0], "π Монте-Карло — прискорення",
             SEQ["pi"], TIMES["pi_process"], TIMES["pi_thread"])
plot_time   (axes[0][1], "π Монте-Карло — час (сек)",
             SEQ["pi"], TIMES["pi_process"], TIMES["pi_thread"])

plot_speedup(axes[1][0], "Факторизація — прискорення",
             SEQ["fact"], TIMES["fact_process"], TIMES["fact_thread"])
plot_time   (axes[1][1], "Факторизація — час (сек)",
             SEQ["fact"], TIMES["fact_process"], TIMES["fact_thread"])

plot_speedup(axes[2][0], "Прості числа — прискорення",
             SEQ["primes"], TIMES["primes_process"], TIMES["primes_thread"])
plot_time   (axes[2][1], "Прості числа — час (сек)",
             SEQ["primes"], TIMES["primes_process"], TIMES["primes_thread"])

plt.tight_layout()
plt.savefig("charts/cpu_bound.png", dpi=150, bbox_inches='tight')
plt.show()
print("Збережено: charts/cpu_bound.png")

# ─── 2. Memory-bound ───────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Memory-bound: транспонування матриці 10000×10000", fontsize=13, fontweight='bold')

plot_speedup(axes[0], "Прискорення",
             SEQ["matrix"], thr_times=TIMES["matrix_thread"])
plot_time   (axes[1], "Час виконання (сек)",
             SEQ["matrix"], thr_times=TIMES["matrix_thread"])

plt.tight_layout()
plt.savefig("charts/memory_bound.png", dpi=150, bbox_inches='tight')
plt.show()
print("Збережено: charts/memory_bound.png")

# ─── 3. I/O-bound ──────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("I/O-bound: підрахунок слів у 1000 файлах", fontsize=13, fontweight='bold')

plot_speedup(axes[0], "Прискорення",
             SEQ["io"], thr_times=TIMES["io_thread"])
plot_time   (axes[1], "Час виконання (сек)",
             SEQ["io"], thr_times=TIMES["io_thread"])

plt.tight_layout()
plt.savefig("charts/io_bound.png", dpi=150, bbox_inches='tight')
plt.show()
print("Збережено: charts/io_bound.png")

print("\nВсі графіки збережено у папці charts/")