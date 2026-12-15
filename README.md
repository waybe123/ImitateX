# ImitateX

![Application Screenshot](docs/images/screenshot.png)

Local research MVP • Windows 11 / CPython 3.12.9

CartPole-v1 only. Use 1 to 30 demonstrations. DAgger aggregates expert labels on two mixed-policy rollouts. Evaluation uses eight independent seeds and success means 500 steps. Playback uses saved observations. Traces are scaled individually to episode length. CPU only. No continuous control, live intervention editor or saved network weights.


## Install and run
```powershell
python -m pip install https://github.com/waybe123/ImitateX/releases/download/v1.0.0/imitatex-1.0.0-py3-none-any.whl
imitatex gui
imitatex benchmark --size 5
```
Open http://127.0.0.1:7860. Use a dedicated environment. CUDA workloads require a compatible PyTorch installation.

## API and reproduction
```python
from imitatex import run
report = run(5)
print(report["rows"])
```
Size controls Expert episodes. CLI views share a complete seeded experiment and retrain on each invocation. Use benchmark for full JSON. Available views include `record train-bc train-dagger evaluate replay compare benchmark`. Timings are local observations and include runtime overhead. See report.json for raw measurements. No external inference service is used.
