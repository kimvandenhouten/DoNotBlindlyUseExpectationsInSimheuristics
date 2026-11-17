base_config = {
    "nsim_long": 5000,
    "distribution": "uniform",
    "max_iters_no_improv": 50,
    "problem": "pfsp_tardiness",
    "seed_simulation": 234,
    "accept": "simulated_annealing",
    "accept_kwargs": {
        "start_temperature": 500,
        "end_temperature": 1,
        "method": "exponential",
        "step": 0.99,
    },
}

base_config_adaptive = {
    "nsim_long": 5000,
    "distribution": "uniform",
    "max_iters_no_improv": 50,
    "problem": "pfsp_tardiness",
    "seed_simulation": 234,
    "strategies": ["mean", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "select_strategy": "roulette_wheel",
    "select_scores": [20, 5, 0.5],
    "select_decay": 0.8,
    "accept": "simulated_annealing",
    "accept_kwargs": {
        "start_temperature": 500,
        "end_temperature": 1,
        "method": "exponential",
        "step": 0.99,
    },
}

base_config_quantile = {
    "nsim_long": 5000,
    "distribution": "uniform",
    "max_iters_no_improv": 50,
    "problem": "pfsp_tardiness",
    "seed_simulation": 234,
    "strategies": ["mean", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "select_strategy": "roulette_wheel",
    "select_scores": [0, 0, 0],
    "select_decay": 1,
    "accept": "simulated_annealing",
    "accept_kwargs": {
        "start_temperature": 500,
        "end_temperature": 1,
        "method": "exponential",
        "step": 0.99,
    },
}
