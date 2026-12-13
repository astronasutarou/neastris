# Installation

Use Python 3.11 or later in an environment supported by Open3D. The code
on these pages was tested with **neastris 0.7.5**. The examples use NumPy
and Matplotlib, which pip installs along with the other runtime dependencies
and the package's crater coefficient tables.

On Debian and Ubuntu, install the system libraries needed by Open3D,
including on machines without a display.

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends -y libegl1 libgl1
```

## Install from PyPI

Create a virtual environment and activate it. The activation command
below is for a POSIX shell. In Windows PowerShell, use
`env\Scripts\Activate.ps1`.

```bash
python -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install neastris
```

To reproduce the examples with the tested [release](https://pypi.org/project/neastris/0.7.5/),
use `python -m pip install neastris==0.7.5` in the environment.
Check which package and version your interpreter imports.

```bash
python -c "import neastris as n; print(n.__version__, n.__file__)"
```

Run the [Quick start](quickstart.md) from outside any source checkout
to use the installed package. A local `neastris` directory can take
precedence over the installed copy.

## Install from source

With Git and access to the repository, install the development version
directly. Replace `master` with a tag or commit hash to select a revision.

```bash
python -m pip install 'git+https://github.com/astronasutarou/neastris.git@master'
```

For an editable installation with the test dependencies, clone the
repository and run the test suite from its root.

```bash
git clone https://github.com/astronasutarou/neastris.git
cd neastris
python -m pip install -e '.[test]'
python -m pytest
```

## Run the notebooks

The [notebook directory](https://github.com/astronasutarou/neastris/tree/master/notebook)
contains the original calculations and plotting code. From the root of
the source checkout, install JupyterLab in the same environment and open
the directory.

```bash
python -m pip install jupyterlab
jupyter lab notebook/
```

Select the kernel for that environment. The
[DAMIT tutorial](tutorials/physical-model.md) reads an external shape
file. All other tutorials construct their meshes locally.

## Build the documentation

In a checkout containing `zensical.toml`, install Zensical and build
the static site. The figures are included, so the build does not run the
notebooks or download the DAMIT file.

```bash
python -m pip install 'zensical>=0.0.70'
zensical build --strict
```

Open a local preview with `zensical serve`.
