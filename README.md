# Physics-informed inverse design of a Kugel sleeve

Reconstruct a sleeve surface that produces prescribed shaft displacements and angular velocities under varying flow, load and torque. The project combines an analytic physical model, kernel shape parameterization, single-stage RKHS-regularized optimization and validation-based parameter selection.

![Nonlinear target curves and forward outputs](Kugel_Inverse_Design_Final/examples/regularized15/best/nonlinear_response.png)

The nonlinear demonstration uses **15 design conditions, 40 validation conditions and 40 test conditions**. Test RMSE is approximately **0.000328 micrometers** in horizontal position, **0.0000312 micrometers** in vertical position and **7.29e-6 rad/s** in spin. The benchmark is synthetic and noiseless. The complete method, measured errors and numerical scope are documented in the [application README](Kugel_Inverse_Design_Final/README.md).

## Run from a local Windows PowerShell terminal

Start in the cloned `Industrial-Kugel-AutoDesign` repository directory. Run each command after the preceding command succeeds. Use Python 3.11 or later.

```powershell
Set-Location -LiteralPath '.\Kugel_Inverse_Design_Final'
```

```powershell
python --version
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe main.py examples/regularized15/selection_targets.npz --output outputs/demo
```

```powershell
.\.venv\Scripts\python.exe plot_nonlinear.py outputs/demo/reconstruction.npz --targets examples/regularized15/selection_targets.npz
```

```powershell
.\.venv\Scripts\python.exe verify_demo.py --result outputs/demo
```

If your Windows installation provides `py` instead of `python`, create the environment with `py -3.11 -m venv .venv`. Continue with the explicit `.venv` executable paths shown above.

## Run in GitHub Codespaces or a Linux/macOS Bash terminal

Codespaces starts at `/workspaces/Industrial-Kugel-AutoDesign`. From that repository root, use:

```bash
cd Kugel_Inverse_Design_Final
```

```bash
python3 --version
```

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python main.py examples/regularized15/selection_targets.npz --output outputs/demo
```

```bash
.venv/bin/python plot_nonlinear.py outputs/demo/reconstruction.npz --targets examples/regularized15/selection_targets.npz
```

```bash
.venv/bin/python verify_demo.py --result outputs/demo
```

If you have already entered `Kugel_Inverse_Design_Final`, skip the first directory-change command. In Bash, use the `.venv/bin/python` paths in this block. Successful reconstruction reports `status gradient_converged`; verification reports `"status": "verified"`. Open `Kugel_Inverse_Design_Final/outputs/demo/nonlinear_response.png` in the Codespaces file explorer to view the generated figure.

Each reconstruction creates a new output directory. For a second run, use `outputs/demo2` consistently in all three reconstruction, plotting and verification commands.

## Choose reconstruction parameters

Run setup once, then edit the variables below for each experiment. Execute each code block separately. Run these commands inside `Kugel_Inverse_Design_Final`.

| Setting | Default | Meaning |
| --- | --- | --- |
| Target file | `examples/regularized15/selection_targets.npz` | Target responses and matching controls |
| Output directory | `outputs/custom01` | A new directory for each experiment |
| N | 15 | Number of design rows; cannot exceed the rows in the input file |
| M | 40 | Number of kernel centers |
| rho | 1.0 | Kernel width divided by center separation |
| kernel | `gaussian` | `gaussian`, `matern32`, `matern52` or `periodic` |
| regularization | 1e-10 | RKHS penalty weight |
| maxiter | 3000 | Optimization iteration limit |
| fit-seconds | 60 | Optimization time budget in seconds |
| gtol | 1e-9 | Scaled projected-gradient stopping tolerance |

The bundled selection file contains 15 design rows. Larger N requires an input file containing more design rows. Increasing time or iteration limits does not guarantee convergence. Parameter changes can change convergence and response errors.

### Codespaces / Bash: editable experiment

Set the input and output paths:

```bash
target_file="examples/regularized15/selection_targets.npz"
output_dir="outputs/custom01"
```

Set the design and optimizer parameters; edit individual values before running:

```bash
n=15
m=40
rho=1.0
kernel="gaussian"
regularization=1e-10
maxiter=3000
fit_seconds=60
gtol=1e-9
```

Run reconstruction. Backslashes continue this single command across lines; keep them at the end of their lines.

```bash
.venv/bin/python main.py "$target_file" \
  --output "$output_dir" \
  --N "$n" \
  --M "$m" \
  --rho "$rho" \
  --kernel "$kernel" \
  --regularization "$regularization" \
  --maxiter "$maxiter" \
  --fit-seconds "$fit_seconds" \
  --gtol "$gtol"
```

Generate the response comparison figure:

```bash
.venv/bin/python plot_nonlinear.py "$output_dir/reconstruction.npz" --targets "$target_file"
```

Open `outputs/custom01/nonlinear_response.png` in the Codespaces file explorer. `summary.json` contains losses, convergence and errors; `reconstruction.npz` contains numerical results. The nonlinear plot expects the continuous-curve data included with the demonstration targets.

### Windows PowerShell: editable experiment

Set the input and output paths:

```powershell
$targetFile = 'examples/regularized15/selection_targets.npz'
$outputDir = 'outputs/custom01'
```

Set the design and optimizer parameters:

```powershell
$n = 15
$m = 40
$rho = 1.0
$kernel = 'gaussian'
$regularization = 1e-10
$maxiter = 3000
$fitSeconds = 60
$gtol = 1e-9
```

Run reconstruction. PowerShell uses a backtick for line continuation; leave no spaces after it.

```powershell
.\.venv\Scripts\python.exe main.py $targetFile `
  --output $outputDir `
  --N $n `
  --M $m `
  --rho $rho `
  --kernel $kernel `
  --regularization $regularization `
  --maxiter $maxiter `
  --fit-seconds $fitSeconds `
  --gtol $gtol
```

Generate the response comparison figure:

```powershell
.\.venv\Scripts\python.exe plot_nonlinear.py "$outputDir/reconstruction.npz" --targets $targetFile
```

The `verify_demo.py` commands in the quick start check reproduction of the demonstration. For custom experiments, inspect the reported convergence, physical checks and response errors in `summary.json`; demonstration regression thresholds are not general design acceptance criteria.

## Run the tests

After installing dependencies and entering the application directory, run the commands for your terminal.

PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```powershell
.\.venv\Scripts\python.exe verify_demo.py
```

Bash:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

```bash
.venv/bin/python verify_demo.py
```

The repository includes 24 tests, including known-answer optimization checks and a real command-line reconstruction. [SPEC.md](Kugel_Inverse_Design_Final/SPEC.md) defines the input/output contracts and regression checks.

See the [application README](Kugel_Inverse_Design_Final/README.md) for automatic regularization selection, JSON/NPZ input formats, the physical model and the recorded nonlinear results.
