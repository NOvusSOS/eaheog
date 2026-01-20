# EOG-HPO SaaS Documentation

## Introduction
EOG-HPO is a cloud-based hyperparameter optimization service that uses the **Emergent Output Geometry (EOG)** algorithm to find the best configuration for AI, Machine Learning, and Deep Learning models.

## Key Features

### 1. Intelligent Optimization
Unlike random or grid search, EOG-HPO uses past evaluation results to intelligently suggest the next set of hyperparameters, converging faster on optimal solutions.

### 2. Client-Side Training
**Your data and model code never leave your machine.** The client SDK only exchanges:
- Hyperparameter configurations (Numerical/Categorical)
- Evaluation scores (Float)

### 3. Session Management
Optimization runs are tracked as "Sessions". The SDK automatically handles:
- **Auto-Resume**: If a script crashes, simply run it again to pick up where you left off.
- **Live Dashboard**: View real-time progress on the web.
- **Local Caching**: Results are saved locally to `eoghpo_session_{id}.json`.

## Installation

```bash
pip install eaheog
# For visualization support (charts/graphs):
pip install "eaheog[viz]"
```

## Quick Start

Here is a complete example of how to optimize a function.

```python
from eaheog import EOGHPOClient
import random

# 1. Initialize Client
client = EOGHPOClient() 
# If not logged in, this will prompt for credentials interactively.
# Alternatively, set EOGHPO_API_KEY environment variable.

# 2. Define your Objective Function
def my_model_training(config):
    # 'config' is a dictionary, e.g., {'learning_rate': 0.01, 'optimizer': 'adam'}
    # Simulate training score
    x = config['x']
    return -(x - 2)**2  # We want to maximize this (peak at x=2)

# 3. Define Search Space
# Tuples (min, max) for numbers. Lists [a, b] for categories.
search_space = {
    'x': (-10.0, 10.0),
    'optimizer': ['adam', 'sgd', 'rmsprop']
}

# 4. Run Optimization
best_result = client.optimize(
    objective_function=my_model_training,
    search_space=search_space,
    n_iterations=50,
    maximize=True,        # True for Accuracy/Score, False for Loss/Error
    objective_name="accuracy"
)

print(f"Best Config: {best_result}")
```

## API Reference

### `EOGHPOClient`

#### `optimize(...)`
The main entry point for running an optimization loop.

- **objective_function** *(callable)*: Function that accepts a dict of params and returns a float.
- **search_space** *(dict)*: 
    - Key: Parameter name (str)
    - Value: `(min, max)` tuple for continuous/integer values, or `[option1, option2]` list for categorical.
- **n_iterations** *(int)*: Number of training runs to perform.
- **maximize** *(bool)*: Set `True` to maximize metric (e.g., Accuracy), `False` to minimize (e.g., Loss).
- **promo_code** *(str, optional)*: Discount code for billing.

#### `estimate_cost(...)`
Get a cost estimate before running a large job.

```python
cost_info = client.estimate_cost(
    n_iterations=100, 
    search_space=search_space
)
```

#### `export_results(filename)`
Exports the history of the current/last session to a CSV file.

## Pricing Model

EOG-HPO charges based on the computational resources used by the optimization engine.

- **Iterations**: More iterations = higher cost.
- **Complexity**: High-dimensional search spaces may incur different rates.

*Note: Free tier promotions are available for students and researchers.*

## Support

For more information, visit:
- **Dashboard**: https://www.eaheog.com/dashboard/overview.html
- **Password Reset**: https://www.eaheog.com/dashboard/reset.html

## Troubleshooting

- **Visualization Errors**: Ensure you have installed `pandas` and `matplotlib` or use `pip install "eaheog[viz]"`.
- **Firewall**: The client communicates with `https://api.eaheog.com`. Ensure outbound HTTPS is allowed.
