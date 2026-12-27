# torchneat-gate

Small logic problems for studying `torchneat.nn.Gate`: what it filters, when, and which argument values make good
defaults. Everything runs on a CPU, with an optional GPU.

## What the gate can do
| Use | Setting | Behaviour |
|---|---|---|
| Passive filter | `static=True` | one mask learned from the weights, the same for every record |
| Active filter | `static=False` | each input's gate also depends on its own value |
| Router | `static=False, dynamic_mode="linear"` | each gate depends on all inputs |

`hard` and `ste` are identical under NEAT, which computes no gradients. `soft` passes a fraction of each input.

## Quick start
```bash
pip install -r requirements.txt
python run.py xor --gate static=False noise=0.25
python run.py xor --distractors 4 --sweep mode levels noise --output sweep.csv
python run.py mux --gate dynamic_mode=linear --set model=route hidden=16
pytest
```
On an NVIDIA GPU install `torchneat[gpu]`, or run `torchneat-install` if the driver is older than CUDA 13.
`gatelab.report.gpu_report()` prints why a GPU is not used.

## Notebook
`notebooks/gate.ipynb` runs top to bottom, locally or on Colab, using the GPU when torchneat reports one.

| Section | Contents |
|---|---|
| 1 | 2-input XOR, gates over generations and per record, oversized networks |
| 2 | modes, levels and the sweep over every option |
| 3 | 3 inputs, base 3, distractors, gate penalty |
| 4 | multiplexer, elementwise against linear, split-subtract model |

## Layout
| File | Contents |
|---|---|
| `gatelab/tasks.py` | XOR and multiplexer truth tables |
| `gatelab/models.py` | `DenseNet`, `RouteNet`, `BinaryStepper`, `PRESET` |
| `gatelab/evolve.py` | training, `Settings` and the per-generation history |
| `gatelab/sweep.py` | option values and comparisons |
| `gatelab/plots.py` | tables and figures |

## Reading the results
| Column | Meaning |
|---|---|
| `solved` | share of seeds that got every training record right |
| `generations` | median generations to get there |
| `test_accuracy` | accuracy with fresh distractor values |
| `relevant` | mean gain on inputs the target depends on, ideally 1 |
| `distractor` | mean gain on the other inputs, ideally 0 |

Fitness is `-(log10(mse) + penalty * mean gain)`. A swept value is worth making a default only if it holds up across
tasks and more seeds.
