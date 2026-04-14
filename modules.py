import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interpolate, stats
from prophet import Prophet
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error
import streamlit as st

def loadUnivariateData(file, type):
    try:
        if type == "csv":
            data = pd.read_csv(file)
        elif type == "xlsx":
            data = pd.read_excel(file)
        if data.shape[1] != 2:
            st.error("Your file must have only two columns.")
            return None
        if not pd.api.types.is_numeric_dtype(data.iloc[:, 1]):
            st.error("The second column must contain numeric data.")
            return None
        x = data.iloc[:, 0].values
        y = data.iloc[:, 1].values
        return x, y
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def loadMultivariateData(file, type):
    pass


# The Approximator app uses four different interpolation methods, with each method implemented as a separate function.
# For univariate time series data, the following methods are implemented:
# 1. PCHIP (Piecewise Cubic Hermite Interpolating Polynomial)
def pchip(x, y):
    pchip = interpolate.PchipInterpolator(x, y)
    return pchip


# 2. Piecewise Linear Interpolation
def piecewiseLinear(x, y):
    linear_interp = interpolate.interp1d(x, y, kind='linear', fill_value="extrapolate")
    return linear_interp


# 3. Cubic Spline Interpolation
def cubicSpline(x, y):
    spline = interpolate.CubicSpline(x, y)
    return spline


# 4. Least Squares Interpolation (with or without scaling and centering)
def leastSquares(x, y):
    mu = np.mean(x)
    sig = np.std(x)
    x_scaled = (x - mu) / sig
    coeff_scaled = np.polyfit(x_scaled, y, 5)
    def model(x_new):
        x_new_scaled = (x_new - mu) / sig
        return np.polyval(coeff_scaled, x_new_scaled)
    return model


