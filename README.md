# Guiding Vector Field Generation via Score-Based Diffusion Model


PyTorch implementation for generating 2D Guiding Vector Fields (GVFs) using score-based diffusion models and learned tangent vector fields. Given a target path or shape represented by sampled waypoints, the pipeline trains:
1. **Score Network (`MLPScore`)** — learns the score field pointing toward the target path distribution.
2. **Tangent Network (`TangentNet`)** — learns a unit-length, divergence/directionally consistent tangent field orthogonal to the score field (with optional orientation supervision controlled by `--lambda-orient`).
3. **Combined Guiding Vector Field (`path_following.py`)** — blends the score and tangent fields to steer agents from arbitrary starting positions onto and along the target path.

---

## Project Structure

```text
.
├── configs/                        # Configuration files (default.yaml)
├── core/                           # Core distributions, paths, dynamics, and simulators
│   ├── base_distributions.py       # Built-in target distributions (circles, polygons, etc.)
│   ├── dynamics.py                 # ODE/SDE vector field wrappers
│   ├── new_shapes.py               # Boundary samplers (RoundedSquare, FigureEight, YJunction)
│   ├── paths.py                    # Conditional probability paths (Uniform, Gaussian, Linear)
│   ├── schedules.py                # Noise and interpolation schedules (LinearAlpha, SquareRootBeta)
│   ├── simulators.py               # Euler and Euler-Maruyama trajectory simulators
│   ├── waypoint_sampleable.py      # PyTorch Sampleable wrapper for core/waypoints.py
│   └── waypoints.py                # Arclength-parameterized shapes and waypoint presets
├── models/
│   └── NNmodels.py                 # MLPScore, TangentNet, MLPVectorField, and trainers
├── saved_model/                    # Pre-trained weights (score.pth, tangent.pth)
│   ├── Hexagon/
│   ├── Octagon/
│   ├── Polygon/
│   ├── SperatedCircles/
│   ├── Square/
│   ├── Triangles/
│   ├── circle/
│   └── doublecircles/
├── scripts/                        # Training and simulation scripts
│   ├── train_score.py              # Train the score network
│   ├── train_tangent.py            # Train the tangent network (supports --lambda-orient)
│   ├── path_following.py           # Run path-following simulation with combined field
│   ├── ablationstudy.py            # Ablation script for directional consistency loss
│   ├── scorevanishing.py           # Score-vanishing analysis script
│   ├── train_linear_flow.py        # Linear conditional flow matching baseline
│   ├── draw_figrue.py              # Vector-field and trajectory visualization helper
│   └── visualize.py                # Drift and tangent field visualization helper
├── tests/
│   └── test_waypoints.py           # Sanity tests for waypoint distributions and presets
├── trans_model/                    # ONNX / RKNN model export utilities
├── utils/
│   ├── device.py                   # Automatic CUDA / MPS / CPU device selection
│   ├── io_utils.py                 # I/O helpers
│   ├── math_utils.py               # Math helpers
│   └── plotting.py                 # Loss and vector-field plotting utilities
├── environment.yml                 # Conda environment specification
├── LICENSE
└── README.md
```

(Note: Folders like saved_model and saved_figure contain sub-folders corresponding to specific tasks such as circle, doublecircles, experiment1, experiment2, etc.)

## Environment Setup

Create and activate the Conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate diffusion
```

2. Training the Models
To train the Score network and the Tangent network from scratch, run the scripts as modules from the root directory:

---

## Scripts and Parameters

### 1. Train the Score Network (`scripts/train_score.py`)

Trains an `MLPScore` network (`dim=2`, `hiddens=[64, 64, 64, 64]`) using `ConditionalScoreMatchingTrainer` on a `UniformProbabilityPath` (`LinearAlpha`, `SquareRootBeta`) and saves weights to `saved_model/<taskname>/score.pth`.

```bash
python -m scripts.train_score [OPTIONS]
```
# Train the score-based diffusion model
python -m scripts.train_score

**Available Parameters:**

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--taskname` | `str` | `"YJunction"` | Output folder name under `saved_model/<taskname>/` and `saved_figure/<taskname>/`. When `--shape` is omitted, also selects the built-in target distribution: `circle`, `doublecircles`, `Polygon`, `SperatedCircles`, `Square`, `Hexagon`, `Octagon`, `RoundedSquare`, `RoundedSquareR1`, `FigureEight`, or `YJunction`. |
| `--shape` | `str` | `None` | Optional waypoint-distribution shape from `core/waypoints.py`: `rounded_square_r0.5`, `rounded_square_r1.0`, `figure_eight`, or `y_junction`. Overrides the `--taskname` sampler when set. |
| `--preset` | `str` | `"uniform"` | Waypoint sampling preset when `--shape` is set: `uniform`, `nonuniform`, or `critical_sparse`. |
| `--num-waypoints` | `int` | `1000` | Number of waypoints sampled when `--shape` is set. |
| `--num-epochs` | `int` | `5000` | Number of training epochs (`lr=1e-3`, `batch_size=512`). |

---

### 2. Train the Tangent Network (`scripts/train_tangent.py`)

Loads the pre-trained score network from `saved_model/<taskname>/score.pth` and trains `TangentNet` (`hiddens=[32, 32, 32, 32]`) using `TangentNetTrainer`, saving weights to `saved_model/<taskname>/tangent.pth`.

```bash
python -m scripts.train_tangent [OPTIONS]
```

**Available Parameters:**

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--taskname` | `str` | `"YJunction"` | Task folder name under `saved_model/<taskname>/` from which `score.pth` is loaded and to which `tangent.pth` is saved. |
| `--shape` | `str` | `None` | Optional shape from `core/waypoints.py` (`rounded_square_r0.5`, `rounded_square_r1.0`, `figure_eight`, `y_junction`). When set, adds an orientation alignment loss term along ordered waypoints weighted by `--lambda-orient`. |
| `--num-steps` | `int` | `5000` | Number of training steps (`batch_size=512`, `lr=1e-3`). |
| `--lambda-dir` | `float` | `1.0` | Weight for the directional consistency loss. |
| `--lambda-div` | `float` | `0.0` | Weight for the divergence regularization loss. |
| `--lambda-orient` | `float` | `1.0` | Weight for the tangent orientation loss when `--shape` is provided. Set `--lambda-orient 0.0` to train strictly from unordered waypoints without orientation supervision. |
| `--unit-tangent` | flag | `False` | If passed, enforces unit norm directly on the `TangentNet` output. |

---

### 3. Run Path-Following Simulation (`scripts/path_following.py`)

Loads `saved_model/<taskname>/score.pth` and `saved_model/<taskname>/tangent.pth` and integrates agent trajectories under the normalized combined guiding vector field:

$$u(x) = \frac{\lambda \, \hat{s}_\theta(x) + (1 - \lambda) \, \tau_\theta(x)}{\|\lambda \, \hat{s}_\theta(x) + (1 - \lambda) \, \tau_\theta(x)\|}, \qquad v_k = \mu \, v_{k-1} + (1 - \mu) \, u(x_k), \qquad x_{k+1} = x_k + \Delta t \, v_k$$

where $\hat{s}_\theta(x)$ is the normalized score field scaled by $\tanh(\text{score\_gain} \cdot \|s_\theta(x)\|)$, $\lambda$ is `--lam`, $\mu$ is `--momentum`, and $\Delta t$ is `--dt`. The resulting vector field and trajectories are plotted and saved to `saved_figure/<taskname>/Pathfollowing.pdf`.

```bash
python -m scripts.path_following [OPTIONS]
```

**Available Parameters:**

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--taskname` | `str` | `"YJunction"` | Task folder name under `saved_model/<taskname>/`. Pre-trained models are provided for `circle`, `doublecircles`, `Polygon`, `SperatedCircles`, `Square`, `Hexagon`, `Octagon`, and `Triangles`. |
| `--shape` | `str` | `None` | Optional shape from `core/waypoints.py` (`rounded_square_r0.5`, `rounded_square_r1.0`, `figure_eight`, `y_junction`) used for waypoint display and shape-specific start positions. |
| `--preset` | `str` | `"uniform"` | Waypoint preset (`uniform`, `nonuniform`, `critical_sparse`) when `--shape` is set. |
| `--num-waypoints` | `int` | `1000` | Number of waypoints to display when `--shape` is set. |
| `--dt` | `float` | `0.02` | Integration time step $\Delta t$. |
| `--steps` | `int` | `5000` | Number of integration steps. |
| `--lam` | `float` | `0.5` | Blending weight $\lambda \in [0, 1]$ between the score field and the tangent field. |
| `--momentum` | `float` | `0.0` | Momentum coefficient $\mu \in [0, 1)$ for velocity smoothing. |

---

## Example Usage

### Run a Pre-Trained Model

```bash
python -m scripts.path_following --taskname SperatedCircles --lam 0.5 --steps 5000
```
💡 Note on switching tasks: To simulate different trajectories, open scripts/path_following.py and modify the taskname variable inside the script (e.g., change it to 'experiment1', 'circle', 'Square', etc.) before running. The script will automatically load the corresponding pre-trained weights from the saved_model folder.

### Train and Run a Custom Shape from Scratch

Train on a `figure_eight` with `nonuniform` waypoints, then train the tangent network with `--lambda-orient` toggled off (`0.0`) vs on (`1.0`), and simulate path following:

```bash
# 1. Train score network
python -m scripts.train_score --taskname FigureEightNonUniform --shape figure_eight --preset nonuniform --num-waypoints 1000 --num-epochs 5000

# 2. Train tangent network without orientation supervision (lambda_orient = 0.0)
python -m scripts.train_tangent --taskname FigureEightNonUniform --shape figure_eight --lambda-orient 0.0 --num-steps 5000

# 3. Run path-following simulation
python -m scripts.path_following --taskname FigureEightNonUniform --shape figure_eight --preset nonuniform --lam 0.5 --momentum 0.5 --steps 5000
```

---

## Testing

Run the waypoint distribution sanity tests:

```bash
python -m tests.test_waypoints
```
