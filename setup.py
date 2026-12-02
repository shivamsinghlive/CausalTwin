from setuptools import setup, find_packages

setup(
    name="causaltwin",
    version="0.2.0",
    description="Generative Patient Digital Twins via DAG-structured Causal Intervention",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.9,<3.13",
    # Core deps are exactly what the package imports.
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "networkx>=3.0",
        "tqdm>=4.62.0",
    ],
    extras_require={
        # Optional libraries that can replace the in-house metric implementations
        # or provide external benchmarks/baselines (workstreams B2 / D).
        "benchmarks": [
            "econml>=0.14",
            "dowhy>=0.11",
            "tslearn>=0.6",
            "lifelines>=0.27",
            "properscoring>=0.1",
            "synthcity>=0.2",
            "sdmetrics>=0.13",
            "netcal>=1.3",
            "fairlearn>=0.9",
            "shap>=0.44",
        ],
        "dev": ["pytest>=7.0", "black>=23.0", "flake8>=6.0", "jupyter>=1.0"],
    },
)
