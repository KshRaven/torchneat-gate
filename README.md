# gate-bench

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KshRaven/torchneat-gate/blob/main/bench.ipynb)

Baselines for `torchneat.nn.Gate`. NEAT optimises the classification loss directly, so gate settings can be compared
without the variance of reinforcement learning.

```
pip install -e "../torchneat[gpu]"     # drop [gpu] without an NVIDIA GPU
pip install -r requirements.txt
python bench.py
pytest
```

## Tasks

| task | label depends on | measures |
|---|---|---|
| `noise` | 4 fixed features of 32 | static selection |
| `context` | one of two blocks, picked by a flag | input dependent selection |
| `routing` | one of four blocks, picked by a one-hot code | several routes |
| `xor` | sign of a product of 2 features of 16 | selection with a non-linear rule |

## Metrics

Test split, best genome of the last generation, gate noise off.

- `loss`, `accuracy`: compare against `baseline` (no gate) on the same task and seed.
- `open`: share of open gates.
- `chance`: the precision of a random selection. A gate is only selecting when `precision` is well above it.
- `precision`, `recall`: open gates against the features the label depends on (`where="input"` only).

## Comparing settings

```
python bench.py --list
python bench.py --tasks context routing --variants baseline static dynamic linear --seeds 0 1 2
python bench.py --variants dynamic --grid init_open=0.7,0.9,0.99 mode=hard,ste
python bench.py --variants dynamic --seeds 0 1 2 --set penalty=0.4 genomes=512
```

Fitness is `-(log10(loss) + penalty * open)`; `--set log_fitness=False` uses the loss itself. Reported losses are unscaled.

Seeds train together, one genus each in a shared population, so every genome is evaluated in one forward pass.
More seeds or genomes make better use of a GPU. A seed's result depends on the other seeds in its batch.

A live view shows the current stage, generation, time left, metrics and finished runs. `--plain` prints lines instead,
which is also what happens when the output is not a terminal.

`--grid` takes any `mn.Gate` argument. `--set` changes the training settings in `functional/train.py`.
The `norm` and `residual` variants isolate the effect of normalisation and the residual path.
`bench.ipynb` runs the tests and the benchmark on Colab or another cloud runtime, with a GPU when one is available,
and plots accuracy, learning curves and the opened gates. Use `--seeds 0 1 2` before reading small differences
between variants.

`bench.py`, `bench.ipynb` and `pytest` list the settings, variants and tasks in use before running.

New set-ups go in `functional/variants.py`, new tasks in `functional/tasks.py`.
