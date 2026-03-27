"""
Вспомогательные функции для визуализации и сохранения результатов.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json


def plot_convergence(histories, method_name, batch_sizes, save_path=None):
    """
    Построение графика сходимости для одного метода.
    
    Показывает, как улучшается лучшее найденное значение с течением итераций
    для разных размеров пакета.
    
    Параметры:
    ----------
    histories : dict
        Словарь {batch_size: список историй по запускам}
    method_name : str
        Название метода (для заголовка)
    batch_sizes : list
        Список размеров пакетов для отображения
    save_path : Path, optional
        Путь для сохранения графика
    """
    plt.figure(figsize=(10, 6))
    
    for batch_size in batch_sizes:
        if batch_size not in histories:
            continue
            
        # Усредняем по всем запускам
        all_histories = np.array(histories[batch_size])
        mean_history = np.mean(all_histories, axis=0)
        std_history = np.std(all_histories, axis=0)
        
        iterations = range(1, len(mean_history) + 1)
        
        # Рисуем среднюю кривую
        plt.plot(iterations, mean_history, 
                 label=f'пакет = {batch_size}', linewidth=2)
        
        # Рисуем область стандартного отклонения
        plt.fill_between(iterations, 
                         mean_history - std_history, 
                         mean_history + std_history, 
                         alpha=0.2)
    
    plt.xlabel('Номер итерации', fontsize=12)
    plt.ylabel('Лучшее найденное значение', fontsize=12)
    plt.title(f'Сходимость метода {method_name.upper()}', fontsize=14)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"График сохранён: {save_path}")
    
    plt.close()


def plot_comparison(histories, method_names, batch_sizes, save_path=None):
    """
    Построение сравнительной диаграммы финальных результатов.
    
    Показывает средние и стандартные отклонения лучших найденных значений
    для всех методов и размеров пакетов.
    
    Параметры:
    ----------
    histories : dict
        Словарь {(method, batch_size): список финальных значений}
    method_names : list
        Список названий методов
    batch_sizes : list
        Список размеров пакетов
    save_path : Path, optional
        Путь для сохранения графика
    """
    plt.figure(figsize=(12, 6))
    
    x = np.arange(len(method_names))
    width = 0.8 / len(batch_sizes)
    
    for i, batch_size in enumerate(batch_sizes):
        final_values = []
        errors = []
        
        for method in method_names:
            key = (method, batch_size)
            if key in histories:
                values = histories[key]
                final_values.append(np.mean(values))
                errors.append(np.std(values))
            else:
                final_values.append(0)
                errors.append(0)
        
        offset = (i - len(batch_sizes) / 2) * width
        bars = plt.bar(x + offset, final_values, width, 
                       label=f'пакет = {batch_size}',
                       yerr=errors, capsize=3, alpha=0.8)
    
    plt.xlabel('Метод оптимизации', fontsize=12)
    plt.ylabel('Лучшее найденное значение', fontsize=12)
    plt.title('Сравнение эффективности методов', fontsize=14)
    plt.xticks(x, [m.upper() for m in method_names])
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3, axis='y')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"График сохранён: {save_path}")
    
    plt.close()


def save_results(histories, metadata, save_path):
    """
    Сохранение результатов эксперимента в JSON файл.
    
    Параметры:
    ----------
    histories : dict
        Словарь с историями оптимизации
    metadata : dict
        Метаданные эксперимента (параметры запуска)
    save_path : Path
        Путь для сохранения
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Преобразуем numpy массивы в списки для сериализации
    serializable = {
        'metadata': metadata,
        'histories': {}
    }
    
    for key, value in histories.items():
        if isinstance(key, tuple):
            str_key = f"{key[0]}_{key[1]}"
        else:
            str_key = str(key)
        
        if isinstance(value, list) and len(value) > 0:
            if isinstance(value[0], np.ndarray):
                serializable['histories'][str_key] = [v.tolist() for v in value]
            else:
                serializable['histories'][str_key] = value
        else:
            serializable['histories'][str_key] = value
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    
    print(f"Результаты сохранены: {save_path}")


def print_summary_table(histories, method_names, batch_sizes):
    """
    Вывод сводной таблицы результатов в консоль.
    
    Параметры:
    ----------
    histories : dict
        Словарь {(method, batch_size): список финальных значений}
    method_names : list
        Список названий методов
    batch_sizes : list
        Список размеров пакетов
    """
    print("\n" + "=" * 70)
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("=" * 70)
    print(f"{'Метод':<18} | {'Размер пакета':<14} | {'Среднее':<12} | {'Стд. откл.':<12}")
    print("-" * 70)
    
    for method in method_names:
        for batch_size in batch_sizes:
            key = (method, batch_size)
            if key in histories:
                values = histories[key]
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"{method:<18} | {batch_size:<14} | {mean_val:<12.6f} | {std_val:<12.6f}")
    
    print("=" * 70)
    
    # Находим лучший метод
    best_key = None
    best_value = float('inf')
    for key, values in histories.items():
        mean_val = np.mean(values)
        if mean_val < best_value:
            best_value = mean_val
            best_key = key
    
    if best_key:
        print(f"\n🏆 Лучший результат: метод {best_key[0].upper()}, "
              f"размер пакета = {best_key[1]}")
        print(f"   Среднее лучшее значение: {best_value:.6f}")
