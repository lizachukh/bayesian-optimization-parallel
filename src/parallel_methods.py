"""
Методы параллельной байесовской оптимизации.
Реализуют различные подходы к выбору пакета точек для одновременного вычисления.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

# Импортируем функции приобретения
from src.acquisition import expected_improvement, upper_confidence_bound, probability_of_improvement


def qei_monte_carlo(X_init, gp_model, best_y, batch_size, n_samples=200, n_restarts=5):
    """
    qEI (quantile Expected Improvement) с использованием метода Монте-Карло.
    
    Параметры:
    ----------
    X_init : np.ndarray
        Начальные точки (не используются, нужны для совместимости)
    gp_model : GaussianProcess
        Обученная модель гауссовского процесса
    best_y : float
        Лучшее найденное значение
    batch_size : int
        Размер пакета
    n_samples : int
        Количество выборок Монте-Карло
    n_restarts : int
        Количество случайных рестартов
    
    Возвращает:
    ----------
    np.ndarray
        Выбранные точки (batch_size x n_dims)
    """
    n_dims = gp_model.bounds.shape[0]
    bounds = gp_model.bounds
    
    def batch_ei_objective(x_flat):
        """
        Целевая функция для оптимизации (отрицательное qEI).
        """
        # Восстанавливаем форму пакета точек
        x = x_flat.reshape(batch_size, n_dims)
        
        # Получаем предсказания модели
        means, variances = gp_model.predict(x)
        stds = np.sqrt(variances + 1e-10)
        
        # Метод Монте-Карло для оценки qEI
        improvements = []
        for _ in range(n_samples):
            # Семплируем значения из апостериорного распределения
            samples = np.random.normal(means, stds)
            # Для каждого сценария смотрим лучшее улучшение в пакете
            batch_improvement = np.max(best_y - samples)
            improvements.append(max(0, batch_improvement))
        
        # Отрицательное qEI для минимизации
        return -np.mean(improvements)
    
    best_value = float('inf')
    best_x = None
    
    # Пробуем несколько случайных начальных точек
    for restart in range(n_restarts):
        # Случайная инициализация точек пакета
        x0 = np.random.uniform(
            bounds[:, 0], bounds[:, 1],
            size=(batch_size, n_dims)
        ).flatten()
        
        try:
            # Локальная оптимизация
            result = minimize(
                batch_ei_objective,
                x0,
                method='L-BFGS-B',
                bounds=np.tile(bounds, (batch_size, 1)),
                options={'maxiter': 100, 'disp': False}
            )
            
            # Сохраняем лучший результат
            if result.fun < best_value:
                best_value = result.fun
                best_x = result.x
        except:
            continue
    
    if best_x is None:
        # Если оптимизация не удалась, возвращаем случайные точки
        return np.random.uniform(bounds[:, 0], bounds[:, 1], size=(batch_size, n_dims))
    
    return best_x.reshape(batch_size, n_dims)


def portfolio_method(X_init, gp_model, best_y, batch_size):
    """
    Портфельный метод (Portfolio Approach).
    Комбинирует несколько стратегий для выбора точек.
    
    Параметры:
    ----------
    X_init : np.ndarray
        Начальные точки
    gp_model : GaussianProcess
        Обученная модель
    best_y : float
        Лучшее найденное значение
    batch_size : int
        Размер пакета
    
    Возвращает:
    ----------
    np.ndarray
        Выбранные точки
    """
    n_dims = gp_model.bounds.shape[0]
    bounds = gp_model.bounds
    
    # Набор стратегий
    strategies = [
        ('ei_0.01', expected_improvement, {'xi': 0.01}),
        ('ei_0.1', expected_improvement, {'xi': 0.1}),
        ('ucb_1', upper_confidence_bound, {'beta': 1.0}),
        ('ucb_2', upper_confidence_bound, {'beta': 2.0}),
        ('ucb_3', upper_confidence_bound, {'beta': 3.0}),
    ]
    
    # Генерируем кандидатов
    n_candidates = 500
    candidates = np.random.uniform(
        bounds[:, 0], bounds[:, 1],
        size=(n_candidates, n_dims)
    )
    
    # Оцениваем каждую стратегию
    scores = np.zeros((len(strategies), n_candidates))
    for i, (name, acq_func, params) in enumerate(strategies):
        try:
            scores[i] = acq_func(candidates, gp_model, best_y, **params)
        except:
            scores[i] = np.random.rand(n_candidates)
    
    selected_points = []
    
    # Выбираем batch_size лучших точек
    for _ in range(batch_size):
        # Находим глобальный максимум
        flat_scores = scores.flatten()
        best_idx = np.argmax(flat_scores)
        
        strategy_idx = best_idx // n_candidates
        candidate_idx = best_idx % n_candidates
        
        selected_points.append(candidates[candidate_idx])
        
        # Наказываем близкие точки
        for i in range(len(strategies)):
            for j in range(n_candidates):
                dist = np.linalg.norm(candidates[candidate_idx] - candidates[j])
                if dist < 0.1:
                    scores[i, j] = -np.inf
    
    return np.array(selected_points)


def local_penalization(X_init, gp_model, best_y, batch_size, theta=0.5):
    """
    Метод локальной штрафной функции (Local Penalization).
    
    Параметры:
    ----------
    X_init : np.ndarray
        Начальные точки
    gp_model : GaussianProcess
        Обученная модель
    best_y : float
        Лучшее найденное значение
    batch_size : int
        Размер пакета
    theta : float
        Параметр штрафа
    
    Возвращает:
    ----------
    np.ndarray
        Выбранные точки
    """
    n_dims = gp_model.bounds.shape[0]
    bounds = gp_model.bounds
    
    # Генерируем кандидатов
    n_candidates = 500
    candidates = np.random.uniform(
        bounds[:, 0], bounds[:, 1],
        size=(n_candidates, n_dims)
    )
    
    selected_points = []
    
    for _ in range(batch_size):
        # Вычисляем EI для всех кандидатов
        try:
            ei_values = expected_improvement(candidates, gp_model, best_y)
        except:
            ei_values = np.random.rand(n_candidates)
        
        # Применяем штраф за близость к уже выбранным точкам
        for point in selected_points:
            distances = np.linalg.norm(candidates - point, axis=1)
            penalty = np.exp(-theta * distances**2)
            ei_values *= penalty
        
        # Выбираем точку с максимальным EI
        best_idx = np.argmax(ei_values)
        selected_points.append(candidates[best_idx])
    
    return np.array(selected_points)


def get_parallel_method(name):
    """
    Возвращает метод параллельной оптимизации по имени.
    
    Параметры:
    ----------
    name : str
        Имя метода ('qei', 'portfolio', 'local_penalization')
    
    Возвращает:
    ----------
    callable
        Функция для выбора пакета точек
    """
    methods = {
        'qei': qei_monte_carlo,
        'portfolio': portfolio_method,
        'local_penalization': local_penalization
    }
    
    if name not in methods:
        raise ValueError(f"Неизвестный метод параллельной оптимизации: {name}")
    
    return methods[name]
