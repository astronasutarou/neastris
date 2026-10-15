# Installation

## Requirements

- Python 3.11 or later.
- Git for installation from the source repository.
- On Ubuntu or Debian, the system libraries used by Open3D:

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends -y libegl1 libgl1
```

## Install from GitHub

Run the following in your Python environment:

```bash
python -m pip install 'git+https://github.com/astronasutarou/neastris.git'
```

## Install a local checkout

```bash
git clone https://github.com/astronasutarou/neastris.git
cd neastris
python -m pip install .
```

For development, install in editable mode with the test dependencies:

```bash
python -m pip install -e '.[test]'
```

## Check the installation

```bash
python -c "import neastris; print(neastris.__version__)"
```

Continue with the [Quick start](quickstart.md).
