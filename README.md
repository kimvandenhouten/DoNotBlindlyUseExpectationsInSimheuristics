# Quantile-Simheuristics 

This repository contains the implementation of the algorithms described in the paper "Do not use expectations in Simheuristics". Simheuristics are a class of optimization algorithms that combine simulation and heuristics to solve stochastic combinatorial optimization problems. 

## Description
Note that we use ALNS-based metaheuristics using (adjusted) implementations from https://alns.readthedocs.io/en/latest/index.html. 

The stochastic optimization problems that are included in this library are:
 - Capacitated vehicle routing problem with uncertain demand.
 - Stochastic permutation flowshop scheduling problem with uncertain processing times and tardiness minimization.

# Installation and reproduing our results
## Installation with uv (after cloning or forking the repository)

We make use of uv (https://github.com/astral-sh/uv) for the installation and testing.

`cd quantile-simheuristics`

`uv sync --all-extras --all-groups`

## Before committing / pushing

We make use of pre-commit (https://pre-commit.com/) for formatting of our files.

`uv run pre-commit install`

`uv run pre-commit run --all-files`

## Running the experiments

`uv run python -m scripts.main_experiments.main_experiments_pfsp`

`uv run python -m scripts.main_experiments.main_experiments_cvrp`

`uv run python -m scripts.main_experiments.skewness_experiments_pfsp`

`uv run python -m scripts.main_experiments.skewness_experiments_cvrp`

`uv run python -m scripts.rebuttal.extra_experiments_cvrp`

`uv run python -m scripts.rebuttal.extra_experiments_pfsp`

`uv run python -m scripts.rebuttal.extra_skewness_experiments_cvrp`

`uv run python -m scripts.rebuttal.extra_skewness_experiments_pfsp`