# 📈 Approximator

A Streamlit app for interpolating and extrapolating univariate time series. Upload a two-column CSV or Excel file, pick a method, and get an estimated value for any new `x`, with plots.

It is aimed at social science data (demography, economics, sociology), where series are often short or widely spaced, such as a population measured every 5 years.

> **Status:** `app.py` does not currently start. See [Known issues](#known-issues).

## Setup

You need Python 3 and the packages in `requirements.txt`.

```bash
git clone https://github.com/nervoustechie/Approximator_TheNumbersAndNationsProject.git
cd Approximator_TheNumbersAndNationsProject

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

## Usage

1. Upload a `.csv` or `.xlsx` file.
2. Choose an interpolation method.
3. Enter the `x` value to estimate. The default is one unit past your last point.
4. Optionally, turn on the static plot (Matplotlib) or the interactive plot (Plotly).

### Input format

The file needs a header row and exactly two columns. The column names can be anything.

| Column | Content | Requirements |
|---|---|---|
| 1st | Independent variable `x` (e.g. year) | Numeric, no duplicates, sorted in increasing order |
| 2nd | Dependent variable `y` (e.g. population) | Numeric |

```csv
year,population
2000,6.1
2005,6.5
2010,6.9
2015,7.4
2020,7.8
```

Date strings such as `2020-01-01` are not supported as `x`. Use a number, such as the year.

## Methods

### Available in the app

| Method | Function | Behavior |
|---|---|---|
| Cubic Spline | `cubicSpline` | Smooth curve through every point. Can overshoot between points. |
| Piecewise Linear | `piecewiseLinear` | Straight lines between points. Extrapolates along the last segment. |
| PCHIP | `pchip` | Smooth curve through every point that preserves monotonicity, so it does not overshoot between points. |
| Least Squares | `leastSquares` | Degree 5 polynomial fit on standardized `x`. Does not necessarily pass through the points. Needs at least 6 points, ideally many more. |

### In `modules.py` only

These are not connected to the interface yet.

| Method | Function | Notes |
|---|---|---|
| Nearest Neighbor | `nearestNeighbor` | Stepwise. Repeats the closest known value. |
| Akima | `akima` | Returns `NaN` outside the data range, so it cannot extrapolate as written. |
| Smoothing Spline | `smoothingSpline` | `s` sets the amount of smoothing; `s=0` passes through every point. Needs at least 4 points. |
| Barycentric | `barycentric` | Single polynomial through every point. Can oscillate strongly with many points. |
| RBF | `rbf` | Incomplete, see [Known issues](#known-issues). |

Each function takes `x` and `y` and returns a callable model:

```python
import numpy as np
from modules import pchip

x = np.array([2000, 2005, 2010, 2015, 2020])
y = np.array([6.1, 6.5, 6.9, 7.4, 7.8])

model = pchip(x, y)
print(model(2012))  # estimate inside the data range
```

### A note on extrapolation

These methods fit the shape of the existing data; they do not model what drives it. Estimates get less reliable the further `x` is from the data, especially with the polynomial and spline methods. The app does not report error or confidence intervals, so compare several methods before relying on a prediction.

## Project structure

```
├── app.py             # Streamlit interface
├── modules.py         # Data loading and interpolation functions
└── requirements.txt   # Dependencies
```

## Known issues

- **`app.py` has an `IndentationError`:** lines 47–79 are indented one level too deep.
- **`app.py` imports `loadMultivariateData`, which `modules.py` does not define:** this raises an `ImportError`. Only univariate data is supported for now.
- **`rbf` raises a `TypeError`:** `RBFInterpolator` is called without its arguments.

## License

Copyright © 2025 José Miguel Santos Roldán, Numbers & Nations Cortporation.

All rights reserved. This code is proprietary and confidential.
Unauthorized copying, modification, use, or distribution is strictly prohibited.
