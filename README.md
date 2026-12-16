# Physics-informed inverse design of a Kugel sleeve

Reconstruct a sleeve surface that produces prescribed shaft displacements and angular velocities under varying flow, load and torque. The project combines an analytic physical model, kernel shape parameterization, single-stage RKHS-regularized optimization and validation-based parameter selection.

![Nonlinear target curves and forward outputs](Kugel_Inverse_Design_Final/examples/regularized15/best/nonlinear_response.png)

The nonlinear demonstration uses **15 design conditions, 40 validation conditions and 40 test conditions**. Test RMSE is approximately **0.000328 micrometers** in horizontal position, **0.0000312 micrometers** in vertical position and **7.29e-6 rad/s** in spin. The benchmark is synthetic and noiseless. The complete method, measured errors and numerical scope are documented in the [application README](Kugel_Inverse_Design_Final/README.md).

## Run from a local Windows PowerShell terminal

Start in the cloned `Industrial-Kugel-AutoDesign` repository directory. Run each command after the preceding command succeeds. Use Python 3.11 or later.

```powershell
Set-Location -LiteralPath '.\Kugel_Inverse_Design_Final'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py examples/regularized15/selection_targets.npz --output outputs/demo
.\.venv\Scripts\python.exe plot_nonlinear.py outputs/demo/reconstruction.npz --targets examples/regularized15/selection_targets.npz
.\.venv\Scripts\python.exe verify_demo.py --result outputs/demo
```

If your Windows installation provides `py` instead of `python`, create the environment with `py -3.11 -m venv .venv`. Continue with the explicit `.venv` executable paths shown above.

## Run in GitHub Codespaces or a Linux/macOS Bash terminal

Codespaces starts at `/workspaces/Industrial-Kugel-AutoDesign`. From that repository root, use:

```bash
cd Kugel_Inverse_Design_Final
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py examples/regularized15/selection_targets.npz --output outputs/demo
.venv/bin/python plot_nonlinear.py outputs/demo/reconstruction.npz --targets examples/regularized15/selection_targets.npz
.venv/bin/python verify_demo.py --result outputs/demo
```

If you have already entered `Kugel_Inverse_Design_Final`, skip the first directory-change command. In Bash, use the `.venv/bin/python` paths in this block. Successful reconstruction reports `status gradient_converged`; verification reports `"status": "verified"`. Open `Kugel_Inverse_Design_Final/outputs/demo/nonlinear_response.png` in the Codespaces file explorer to view the generated figure.

Each reconstruction creates a new output directory. For a second run, use `outputs/demo2` consistently in all three reconstruction, plotting and verification commands.

## Run the tests

After installing dependencies and entering the application directory, run the commands for your terminal.

PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe verify_demo.py
```

Bash:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python verify_demo.py
```

The repository includes 24 tests, including known-answer optimization checks and a real command-line reconstruction. [SPEC.md](Kugel_Inverse_Design_Final/SPEC.md) defines the input/output contracts and regression checks.

See the [application README](Kugel_Inverse_Design_Final/README.md) for automatic regularization selection, JSON/NPZ input formats, the physical model and the recorded nonlinear results.
