"""
Функции приобретения (Acquisition Functions).
Определяют, какие точки стоит выбирать для следующего вычисления,
балансируя между исследованием (exploration) и эксплуатацией (exploitation).
"""

import numpy as np
from scipy.stats import norm


def expected_improvement(X, gp_model, best_y, xi=0.01):
    """
    Ожидаемое улучшение (Expected Improvement, EI).
    
    Классическая функция приобретения. Учитывает как вероятность улучшения,
    так и величину ожидаемого улучшения.
    
    Параметры:
    ----------
    X : np.ndarray
        Точки для оценки (n_points x n_dims)
    gp_model : GaussianProcess
        Обученная модель гауссовского процесса
    best_y : float
        Лучшее найденное значение целевой функции
    xi : float
        Параметр, управляющий балансом исследования/эксплуатации.
        Большие значения усиливают исследование.
    
    Возвращает:
    ----------
    np.ndarray
        Значения ожидаемого улучшения для каждой точки
    """
    mean, variance = gp_model.predict(X)
    std = np.sqrt(variance)
    
    # Вычисляем улучшение (положительное, если предсказание лучше best_y)
    improvement = best_y - mean - xi
    
    # z-оценка для нормального распределения
    z = improvement / (std + 1e-9)  # добавляем малое число для устойчивости
    
    # EI = улучшение * Φ(z) + σ * φ(z)
    ei = improvement * norm.cdf(z) + std * norm.pdf(z)
    
    # В точках с нулевой дисперсией EI = 0
    ei[std == 0] = 0
    
    return ei


def probability_of_improvement(X, gp_model, best_y, xi=0.01):
    """
    Вероятность улучшения (Probability of Improvement, PI).
    
    Учитывает только вероятность того, что значение в точке будет лучше текущего,
    без учёта величины улучшения.
    
    Параметры:
    ----------
    X : np.ndarray
        Точки для оценки
    gp_model : GaussianProcess
        Обученная модель
    best_y : float
        Лучшее найденное значение
    xi : float
        Параметр, управляющий исследованием/эксплуатацией
    
    Возвращает:
    ----------
    np.ndarray
        Вероятность улучшения для каждой точки
    """
    mean, variance = gp_model.predict(X)
    std = np.sqrt(variance)
    
    improvement = best_y - mean - xi
    z = improvement / (std + 1e-9)
    
    return norm.cdf(z)


def upper_confidence_bound(X, gp_model, beta=2.0):
    """
    Верхняя доверительная граница (Upper Confidence Bound, UCB).
    
    Использует принцип "оптимизма в условиях неопределённости":
    выбирает точку с максимальным значением mean + β * σ.
    
    Параметры:
    ----------
    X : np.ndarray
        Точки для оценки
    gp_model : GaussianProcess
        Обученная модель
    beta : float
        Коэффициент, управляющий исследованием (чем больше, тем больше исследование)
    
    Возвращает:
    ----------
    np.ndarray
        Значения UCB для каждой точки
    """
    mean, variance = gp_model.predict(X)
    std = np.sqrt(variance)
    
    return mean + beta * std


def get_acquisition(name):
    """
    Возвращает функцию приобретения по имени.
    
    Параметры:
    ----------
    name : str
        Имя функции ('ei', 'pi', 'ucb')
    
    Возвращает:
    ----------
    callable
        Запрошенная функция приобретения
    """
    acquisitions = {
        'ei': expected_improvement,
        'pi': probability_of_improvement,
        'ucb': upper_confidence_bound
    }
    
    if name not in acquisitions:
        raise ValueError(f"Неизвестная функция приобретения: {name}")
    
    return acquisitions[name]
