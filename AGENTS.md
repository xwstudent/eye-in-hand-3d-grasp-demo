# Project Guidelines

## Environment
- OS: WSL2 Ubuntu 22.04
- Conda environment: `grasp3d` (Python 3.10)
- Core dependencies: `open3d`, `numpy`, `scipy`, `opencv-python`, `pytest`
- Always run commands inside the `grasp3d` environment.

## Commands
- Activate environment: `conda activate grasp3d`
- Run tests: `pytest`
- Check git changes: `git status` and `git diff`

## Rules
- Respond in Chinese (中文回复).
- Keep changes minimal and strictly scoped to the requested task.
- Do not modify files outside this repository.
- After code changes, run `pytest` (or relevant verification script) and summarize what changed.
- Do not commit large data files, point cloud caches, or secrets.
