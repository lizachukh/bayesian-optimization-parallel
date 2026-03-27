"""
Гауссовский процесс (Gaussian Process) — суррогатная модель.
Использует scikit-learn для стабильности.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
import warnings

warnings.filterwarnings('ignore')


class GaussianProcess:
    """
    Обёртка над гауссовским процессом из scikit-learn.
    """
    
    def __init__(self, bounds, noise=1e-6):
        """
        Инициализация.
        
        Параметры:
        ----------
        bounds : np.ndarray
            Границы области поиска
        noise : float
            Уровень шума наблюдений
        """
        self.bounds = bounds
        self.noise = noise
        self.model = None
        self.is_fitted = False
    
    def fit(self, X, y):
        """
        Обучает гауссовский процесс на данных.
        """
        # Простое ядро RBF для стабильности
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=self.noise,
            n_restarts_optimizer=5,
            random_state=42
        )
        
        # Преобразуем y в одномерный массив
        y_flat = y.ravel() if y.ndim > 1 else y
        
        # Обучаем модель
        self.model.fit(X, y_flat)
        self.is_fitted = True
    
    def predict(self, X):
        """
        Предсказывает среднее и дисперсию в точках X.
        """
        if not self.is_fitted:
            raise ValueError("Модель ещё не обучена. Сначала вызовите fit().")
        
        mean, std = self.model.predict(X, return_std=True)
        variance = std ** 2
        
        return mean, variance
    
    def sample(self, X, n_samples=1):
        """
        Генерирует выборки из апостериорного распределения.
        """
        if not self.is_fitted:
            raise ValueError("Модель ещё не обучена. Сначала вызовите fit().")
        
        mean, variance = self.predict(X)
        samples = np.random.normal(mean, np.sqrt(variance), size=(n_samples, len(mean)))
        
        return samples
