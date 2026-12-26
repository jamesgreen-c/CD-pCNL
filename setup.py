"""
Setup comments:
Install using:                pip install -e .
"""
from pathlib import Path
from setuptools import setup, find_packages


HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")
setup(
    name="CD-pCNL",
    version="0.2.0",
    description="CD-SSM particle smoothing with local pre-conditioned Crank-Nicolson (Langevin) proposals (JAX).",
    long_description=README,
    long_description_content_type="text/markdown",
    author="James Green",
    url="https://github.com/jamesgreen-c/CD-pCNL",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=(HERE / "requirements.txt").read_text().splitlines(),
    extras_require={"test": ["pytest>=8"]},
    include_package_data=True,
    zip_safe=False,
    keywords=[
        "jax",
        "state-space-models",
        "monte-carlo",
        "particle-filter",
        "particle-smoother",
        "particle-mcmc",
        "bayesian",
        "continuous-time",
        "pCN"
    ],
)
