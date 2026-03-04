
import time
import math
import random
import string
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from multiprocessing import Pool
import threading
import numpy as np


# УТИЛІТИ

def measure_time(func, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def print_result(label, elapsed, speedup=None):
    s = f"  {label:<35} {elapsed:.4f} сек"
    if speedup:
        s += f"  (прискорення: {speedup:.2f}x)"
    print(s)


# ТИП 1: CPU-BOUND ЗАДАЧІ

# --- 1.1 Число π методом Монте-Карло ---

def monte_carlo_chunk(n):
    """Підрахунок влучань у чверть кола для n точок."""
    inside = 0
    for _ in range(n):
        x, y = random.random(), random.random()
        if x*x + y*y <= 1.0:
            inside += 1
    return inside


def pi_sequential(total_iterations):
    inside = monte_carlo_chunk(total_iterations)
    return 4 * inside / total_iterations


def pi_parallel(total_iterations, n_workers, executor_class):
    chunk = total_iterations // n_workers
    chunks = [chunk] * n_workers
    chunks[-1] += total_iterations - chunk * n_workers  

    with executor_class(max_workers=n_workers) as ex:
        results = list(ex.map(monte_carlo_chunk, chunks))

    inside = sum(results)
    return 4 * inside / total_iterations


# --- 1.2 Факторизація великих чисел ---

def factorize(n):
    """Повертає список простих множників числа n."""
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def factorize_sequential(numbers):
    return [factorize(n) for n in numbers]


def factorize_parallel(numbers, n_workers, executor_class):
    with executor_class(max_workers=n_workers) as ex:
        return list(ex.map(factorize, numbers))


# --- 1.3 Прості числа в діапазоні ---

def sieve_range(args):
    """Сито Ератосфена для підрезультату [start, end)."""
    start, end = args
    is_prime = [True] * (end - start)
    if start < 2:
        for i in range(max(0, 2 - start)):
            is_prime[i] = False

    for p in range(2, int(end**0.5) + 1):
        first = max(p*p, ((start + p - 1) // p) * p)
        for j in range(first, end, p):
            is_prime[j - start] = False

    return [start + i for i, v in enumerate(is_prime) if v]


def primes_sequential(limit):
    return sieve_range((2, limit))


def primes_parallel(limit, n_workers, executor_class):
    chunk = limit // n_workers
    ranges = [(i * chunk, (i + 1) * chunk if i < n_workers - 1 else limit)
               for i in range(n_workers)]
    with executor_class(max_workers=n_workers) as ex:
        parts = list(ex.map(sieve_range, ranges))
    return sorted(p for part in parts for p in part)



# ТИП 2: MEMORY-BOUND ЗАДАЧІ

MATRIX_SIZE = 10_000

def generate_matrix():
    print("  Генерація матриці 10000x10000 ...", end=" ", flush=True)
    m = np.random.randint(0, 100, size=(MATRIX_SIZE, MATRIX_SIZE), dtype=np.int32)
    print("готово")
    return m


def transpose_sequential(matrix):
    return matrix.T.copy()


def transpose_chunk(args):
    """Транспонування блоку рядків."""
    matrix, row_start, row_end = args
    return matrix[row_start:row_end, :].T.copy()


def transpose_parallel(matrix, n_workers):
    chunk = MATRIX_SIZE // n_workers
    ranges = [(matrix, i * chunk, (i + 1) * chunk if i < n_workers - 1 else MATRIX_SIZE)
               for i in range(n_workers)]

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(transpose_chunk, ranges))

    return np.hstack(parts)


# ТИП 3: I/O-BOUND ЗАДАЧІ

TEST_DIR = "/tmp/lab_io_test"

def generate_test_files(n_files=1000, words_per_file=500):
    """Генерація тестових файлів та директорій."""
    if os.path.exists(TEST_DIR):
        shutil.rmtree(TEST_DIR)

    vocab = ["hello", "world", "python", "parallel", "thread", "process",
             "data", "file", "word", "count", "lab", "work", "test", "random"]

    for i in range(n_files):
        subdir = os.path.join(TEST_DIR, f"dir_{i % 20}", f"subdir_{i % 5}")
        os.makedirs(subdir, exist_ok=True)
        filepath = os.path.join(subdir, f"file_{i}.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            words = [random.choice(vocab) for _ in range(words_per_file)]
            f.write(" ".join(words))

    print(f"  Згенеровано {n_files} файлів у {TEST_DIR}")


def collect_text_files(directory):
    """Рекурсивно збирає всі .txt файли."""
    paths = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if fname.endswith(".txt"):
                paths.append(os.path.join(root, fname))
    return paths


def count_words_in_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return len(f.read().split())


def io_sequential(file_paths):
    return sum(count_words_in_file(fp) for fp in file_paths)


def io_parallel(file_paths, n_workers):
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        counts = list(ex.map(count_words_in_file, file_paths))
    return sum(counts)


# ЗАПУСК ТЕСТІВ

WORKER_COUNTS = [1, 2, 4, 6, 8, 12]


def run_cpu_tests():
    print_header("ТИП 1: CPU-BOUND ЗАДАЧІ")

    # --- π Монте-Карло ---
    print("\n[1.1] Число π методом Монте-Карло (100_000_000 ітерацій)\n")
    N = 100_000_000

    _, t_seq = measure_time(pi_sequential, N)
    print_result("Sequential", t_seq)

    for w in WORKER_COUNTS:
        _, t = measure_time(pi_parallel, N, w, ProcessPoolExecutor)
        print_result(f"ProcessPool  workers={w}", t, t_seq / t)

    print()
    for w in WORKER_COUNTS:
        _, t = measure_time(pi_parallel, N, w, ThreadPoolExecutor)
        print_result(f"ThreadPool   workers={w}", t, t_seq / t)

    # --- Факторизація ---
    print("\n[1.2] Факторизація 200 великих чисел\n")
    numbers = [random.randint(10**12, 10**13) for _ in range(200)]

    _, t_seq = measure_time(factorize_sequential, numbers)
    print_result("Sequential", t_seq)

    for w in WORKER_COUNTS:
        _, t = measure_time(factorize_parallel, numbers, w, ProcessPoolExecutor)
        print_result(f"ProcessPool  workers={w}", t, t_seq / t)

    print()
    for w in WORKER_COUNTS:
        _, t = measure_time(factorize_parallel, numbers, w, ThreadPoolExecutor)
        print_result(f"ThreadPool   workers={w}", t, t_seq / t)

    # --- Прості числа ---
    print("\n[1.3] Прості числа до 50_000_000\n")
    LIMIT = 50_000_000

    _, t_seq = measure_time(primes_sequential, LIMIT)
    print_result("Sequential", t_seq)

    for w in WORKER_COUNTS:
        _, t = measure_time(primes_parallel, LIMIT, w, ProcessPoolExecutor)
        print_result(f"ProcessPool  workers={w}", t, t_seq / t)

    print()
    for w in WORKER_COUNTS:
        _, t = measure_time(primes_parallel, LIMIT, w, ThreadPoolExecutor)
        print_result(f"ThreadPool   workers={w}", t, t_seq / t)


def run_memory_tests():
    print_header("ТИП 2: MEMORY-BOUND ЗАДАЧІ")
    print("\n[2.1] Транспонування матриці 10000×10000\n")

    matrix = generate_matrix()

    _, t_seq = measure_time(transpose_sequential, matrix)
    print_result("Sequential (numpy .T)", t_seq)

    for w in WORKER_COUNTS:
        _, t = measure_time(transpose_parallel, matrix, w)
        print_result(f"ThreadPool   workers={w}", t, t_seq / t)


def run_io_tests():
    print_header("ТИП 3: I/O-BOUND ЗАДАЧІ")
    print("\n[3.1] Підрахунок слів у 1000 текстових файлах\n")

    generate_test_files(n_files=1000, words_per_file=500)
    file_paths = collect_text_files(TEST_DIR)
    print(f"  Знайдено файлів: {len(file_paths)}\n")

    _, t_seq = measure_time(io_sequential, file_paths)
    print_result("Sequential", t_seq)

    for w in WORKER_COUNTS:
        _, t = measure_time(io_parallel, file_paths, w)
        print_result(f"ThreadPool   workers={w}", t, t_seq / t)

    # Прибираємо тимчасові файли
    shutil.rmtree(TEST_DIR, ignore_errors=True)


# MAIN

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  ЛАБОРАТОРНА РОБОТА: ПАРАЛЕЛЬНА ОБРОБКА ЗАДАЧ")
    print("  Python | 6 ядер CPU")
    print("="*60)

    run_cpu_tests()
    run_memory_tests()
    run_io_tests()

    print("\n" + "="*60)
    print("  ЗАВЕРШЕНО")
    print("="*60 + "\n")