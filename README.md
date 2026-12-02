# Orbital Dynamics Lab

A Python project for orbital mechanics calculations and interactive
3D visualization of Earth satellite orbits.

The project provides conversions between Cartesian state vectors and
Keplerian orbital elements, along with interactive visualization
of elliptical orbits.

## Requirements

- Python 3.11 or 3.12
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Installation

Clone the repository:

```bash
git clone https://github.com/alexid4774/orbital-dynamics-lab.git
cd orbital-dynamics-lab
```

Install the project and its dependencies:

```bash
uv sync
```

The project uses `pyproject.toml` and `uv.lock` for
dependency management.

The `quality` dependency group is installed by default.

## Running the Applications

### Orbital Element Converter

```bash
uv run orbit-converter
```

Convert between Cartesian states and Keplerian orbital elements.

The computational core uses SI units:

- Position: metres (m)
- Velocity: metres per second (m/s)
- Gravitational parameter: m^3/s^2
- Angles: radians

Keplerian elements are ordered as:

`[a, e, i, omega, RAAN, nu]`

The graphical interface displays distances in kilometres
and angles in degrees.

### Orbit Visualizer

```bash
uv run orbit-visualizer
```

The visualization interface supports eccentricities
from 0 to 0.99.

## Managing Dependencies

Add a runtime dependency:

```bash
uv add numpy
```

Add a code-quality tool:

```bash
uv add --group quality ruff
```

Update the environment:

```bash
uv sync
```

## Code Quality

The project uses Ruff for code quality and formatting checks.

Check code:

```bash
uv run ruff check .
```

Apply automatic fixes:

```bash
uv run ruff check --fix .
```

Format code:

```bash
uv run ruff format .
```

Check formatting:

```bash
uv run ruff format --check .
```
