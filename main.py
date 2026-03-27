"""
Главный скрипт для проведения вычислительного эксперимента.
Сравнивает последовательную байесовскую оптимизацию с параллельными методами.
"""

import numpy as np
import time
import warnings
from pathlib import Path

# Импортируем модули проекта
from src.test_functions import get_function
from src.gp_model import GaussianProcess
from src.acquisition import expected_improvement
from src.parallel_methods import get_parallel_method
from src.utils import plot_convergence, plot_comparison, save_results, print_summary_table

# Игнорируем предупреждения для чистоты вывода
warnings.filterwarnings('ignore')


def sequential_optimization(func, bounds, n_iterations, gp_model=None):
    """
    Последовательная байесовская оптимизация (размер пакета = 1).
    
    Классический подход: на каждой итерации выбирается одна точка,
    вычисляется значение функции, затем модель обновляется.
    
    Параметры:
    ----------
    func : callable
        Целевая функция для оптимизации
    bounds : np.ndarray
        Границы области поиска
    n_iterations : int
        Количество итераций (после начальных точек)
    gp_model : GaussianProcess, optional
        Модель гауссовского процесса (создаётся новая, если не указана)
    
    Возвращает:
    ----------
    history : list
        История лучших найденных значений (на каждой итерации)
    X : np.ndarray
        Все посещённые точки
    y : np.ndarray
        Значения функции в посещённых точках
    """
    n_dims = bounds.shape[0]
    
    # Начальные точки (латинский гиперкуб для равномерного покрытия)
    n_initial = max(5, 2 * n_dims)
    X = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(n_initial, n_dims))
    y = np.array([func(x) for x in X])
    
    # История лучших значений
    best_values = [np.min(y)]
    
    # Создаём модель, если не передана
    if gp_model is None:
        gp_model = GaussianProcess(bounds)
    
    for iteration in range(n_iterations):
        # Обучаем модель на всех данных
        gp_model.fit(X, y)
        
        # Генерируем кандидатов (случайные точки для оценки)
        n_candidates = 1000
        candidates = np.random.uniform(
            bounds[:, 0], bounds[:, 1],
            size=(n_candidates, n_dims)
        )
        
        # Вычисляем функцию приобретения (Expected Improvement)
        best_y = np.min(y)
        ei_values = expected_improvement(candidates, gp_model, best_y)
        
        # Выбираем точку с максимальным EI
        best_idx = np.argmax(ei_values)
        X_new = candidates[best_idx:best_idx + 1]
        y_new = func(X_new[0])
        
        # Добавляем новую точку в набор данных
        X = np.vstack([X, X_new])
        y = np.append(y, y_new)
        
        # Обновляем историю лучших значений
        best_values.append(np.min(y))
    
    return best_values, X, y


def parallel_optimization(func, bounds, n_iterations, batch_size, method_name, gp_model=None):
    """
    Параллельная байесовская оптимизация.
    
    На каждой итерации выбирается пакет точек, которые можно вычислять
    одновременно на разных процессорах.
    
    Параметры:
    ----------
    func : callable
        Целевая функция
    bounds : np.ndarray
        Границы области поиска
    n_iterations : int
        Количество итераций (пакетов)
    batch_size : int
        Размер пакета (количество точек на итерацию)
    method_name : str
        Название метода параллельного выбора точек
    gp_model : GaussianProcess, optional
        Модель гауссовского процесса
    
    Возвращает:
    ----------
    history : list
        История лучших найденных значений (после каждого пакета)
    X : np.ndarray
        Все посещённые точки
    y : np.ndarray
        Значения функции в посещённых точках
    """
    n_dims = bounds.shape[0]
    
    # Получаем функцию для выбора пакета точек
    parallel_method = get_parallel_method(method_name)
    
    # Начальные точки
    n_initial = max(5, 2 * n_dims)
    X = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(n_initial, n_dims))
    y = np.array([func(x) for x in X])
    
    # История лучших значений
    best_values = [np.min(y)]
    
    # Создаём модель, если не передана
    if gp_model is None:
        gp_model = GaussianProcess(bounds)
    
    for iteration in range(n_iterations):
        # Обучаем модель
        gp_model.fit(X, y)
        
        # Выбираем пакет точек
        best_y = np.min(y)
        X_batch = parallel_method(X, gp_model, best_y, batch_size)
        
        # Вычисляем значения для всего пакета (можно распараллелить!)
        y_batch = np.array([func(x) for x in X_batch])
        
        # Добавляем все точки из пакета
        X = np.vstack([X, X_batch])
        y = np.append(y, y_batch)
        
        # Обновляем историю лучших значений
        best_values.append(np.min(y))
    
    return best_values, X, y


def run_experiment():
    """
    Запуск полного вычислительного эксперимента.
    
    Сравнивает:
    - Последовательную оптимизацию (batch=1)
    - qEI — метод Монте-Карло для ожидаемого улучшения
    - Portfolio — портфельный метод (комбинация стратегий)
    - Local Penalization — метод локальной штрафной функции
    
    Для разных размеров пакетов (от 2 до примерно √N).
    """
    
    # ==================== НАСТРОЙКИ ЭКСПЕРИМЕНТА ====================
    
    # Параметры эксперимента
    FUNCTION_NAME = 'branin'      # тестовая функция: branin, ackley, rosenbrock
    DIMENSION = 2                 # размерность (для Ackley и Rosenbrock)
    
    N_BATCHES = 20                # количество итераций (пакетов)
    N_TRIALS = 5                  # количество повторений для усреднения
    
    # Размеры пакетов для тестирования
    # batch=1 — последовательный режим
    BATCH_SIZES = [1, 2, 3, 5]   # 5 ≈ √25
    
    # Методы для сравнения
    # sequential — специальный случай (не требует отдельной реализации)
    METHODS = {
        'sequential': None,           # последовательный (batch=1)
        'qei': 'qei',                 # qEI метод Монте-Карло
        'portfolio': 'portfolio',     # портфельный метод
        'local_pen': 'local_penalization'  # локальная штрафная функция
    }
    
    # ==================== ЗАГРУЗКА ТЕСТОВОЙ ФУНКЦИИ ====================
    
    if FUNCTION_NAME in ['ackley', 'rosenbrock']:
        func, bounds, dim = get_function(FUNCTION_NAME, dim=DIMENSION)
    else:
        func, bounds, dim = get_function(FUNCTION_NAME)
    
    print("=" * 70)
    print("ЭКСПЕРИМЕНТ ПО СРАВНЕНИЮ МЕТОДОВ БАЙЕСОВСКОЙ ОПТИМИЗАЦИИ")
    print("=" * 70)
    print(f"Тестовая функция: {FUNCTION_NAME.upper()}")
    print(f"Размерность пространства: {dim}")
    print(f"Количество итераций (пакетов): {N_BATCHES}")
    print(f"Количество повторений: {N_TRIALS}")
    print(f"Размеры пакетов: {BATCH_SIZES}")
    print(f"Методы: {list(METHODS.keys())}")
    print("=" * 70)
    
    # ==================== ПРОВЕДЕНИЕ ЭКСПЕРИМЕНТА ====================
    
    # Словарь для хранения результатов
    # Ключ: (название_метода, размер_пакета)
    # Значение: список историй лучших значений по запускам
    histories = {}
    
    # Словарь для хранения финальных лучших значений
    final_values = {}
    
    for method_name, method_key in METHODS.items():
        for batch_size in BATCH_SIZES:
            
            # Пропускаем несоответствующие комбинации
            if method_name == 'sequential' and batch_size != 1:
                continue
            if method_name != 'sequential' and batch_size == 1:
                continue
            
            print(f"\n▶ Запуск: {method_name.upper()}, размер пакета = {batch_size}")
            
            all_histories = []
            all_final_values = []
            start_time = time.time()
            
            for trial in range(N_TRIALS):
                print(f"   Прогон {trial + 1}/{N_TRIALS}", end='', flush=True)
                
                if method_name == 'sequential':
                    history, _, _ = sequential_optimization(
                        func, bounds, N_BATCHES
                    )
                else:
                    history, _, _ = parallel_optimization(
                        func, bounds, N_BATCHES, batch_size, method_key
                    )
                
                all_histories.append(history)
                all_final_values.append(history[-1])
                
                print(f" → лучшее значение: {history[-1]:.8f}")
            
            elapsed_time = time.time() - start_time
            
            # Сохраняем результаты
            histories[(method_name, batch_size)] = all_histories
            final_values[(method_name, batch_size)] = all_final_values
            
            # Статистика
            mean_best = np.mean(all_final_values)
            std_best = np.std(all_final_values)
            print(f"    Среднее лучшее значение: {mean_best:.8f} ± {std_best:.8f}")
            print(f"    Время выполнения: {elapsed_time:.2f} сек")
    
    # ==================== СОЗДАНИЕ ГРАФИКОВ ====================
    
    print("\n" + "=" * 70)
    print("ГЕНЕРАЦИЯ ГРАФИКОВ")
    print("=" * 70)
    
    # Создаём папку для результатов
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    # 1. Графики сходимости для каждого метода
    for method_name in METHODS.keys():
        method_histories = {}
        
        for batch_size in BATCH_SIZES:
            key = (method_name, batch_size)
            if key in histories:
                method_histories[batch_size] = histories[key]
        
        if method_histories:
            save_path = results_dir / f'convergence_{method_name}.png'
            plot_convergence(method_histories, method_name, 
                            [bs for bs in BATCH_SIZES if bs in method_histories],
                            save_path)
    
    # 2. Сравнительная диаграмма
    # Собираем финальные значения для всех комбинаций
    comparison_data = {}
    for method_name in METHODS.keys():
        for batch_size in BATCH_SIZES:
            key = (method_name, batch_size)
            if key in final_values:
                comparison_data[key] = final_values[key]
    
    plot_comparison(comparison_data, list(METHODS.keys()), BATCH_SIZES,
                   results_dir / 'comparison.png')
    
    # ==================== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ====================
    
    metadata = {
        'function': FUNCTION_NAME,
        'dimension': dim,
        'n_batches': N_BATCHES,
        'n_trials': N_TRIALS,
        'batch_sizes': BATCH_SIZES,
        'methods': list(METHODS.keys())
    }
    
    save_results(histories, metadata, results_dir / 'results.json')
    
    # ==================== ВЫВОД СВОДНОЙ ТАБЛИЦЫ ====================
    
    print_summary_table(final_values, list(METHODS.keys()), BATCH_SIZES)
    
    # ==================== АНАЛИЗ И ВЫВОДЫ ====================
    
    print("\n" + "=" * 70)
    print("АНАЛИЗ РЕЗУЛЬТАТОВ")
    print("=" * 70)
    
    # Сравниваем последовательный режим с параллельными
    seq_key = ('sequential', 1)
    if seq_key in final_values:
        seq_mean = np.mean(final_values[seq_key])
        print(f"\n Базовый уровень (последовательный): {seq_mean:.8f}")
        
        print("\n Сравнение с параллельными методами:")
        print("-" * 50)
        
        for method in ['qei', 'portfolio', 'local_pen']:
            for batch_size in [2, 3, 5]:
                key = (method, batch_size)
                if key in final_values:
                    mean_val = np.mean(final_values[key])
                    improvement = (seq_mean - mean_val) / abs(seq_mean) * 100
                    
                    if improvement > 0:
                        print(f"   {method.upper()} (пакет={batch_size}): "
                              f"{mean_val:.8f} (лучше на {improvement:.1f}%)")
                    else:
                        print(f"   {method.upper()} (пакет={batch_size}): "
                              f"{mean_val:.8f} (хуже на {-improvement:.1f}%)")
    
    # Вывод рекомендаций
    print("\n" + "=" * 70)
    print("ВЫВОДЫ И РЕКОМЕНДАЦИИ")
    print("=" * 70)
    
    # Находим лучший метод
    best_key = None
    best_value = float('inf')
    for key, values in final_values.items():
        mean_val = np.mean(values)
        if mean_val < best_value:
            best_value = mean_val
            best_key = key
    
    if best_key:
        print(f"\n Лучший результат получен методом {best_key[0].upper()}")
        print(f"   с размером пакета {best_key[1]}")
        print(f"   Среднее лучшее значение: {best_value:.8f}")
    
    print("\n Рекомендации по выбору метода:")
    print("   1. Если есть возможность распараллеливания — используйте параллельные методы")
    print("   2. Для малых пакетов (2-3 точки) хорошо работает qEI")
    print("   3. Для больших пакетов (≥5) портфельный метод показывает стабильные результаты")
    print("   4. Метод локальной штрафной функции — простой и быстрый вариант")
    
    print("\n" + "=" * 70)
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print(f"Результаты сохранены в папке: {results_dir.absolute()}")
    print("=" * 70)


if __name__ == "__main__":
    run_experiment()
