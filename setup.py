from setuptools import setup, find_packages

setup(
    name="causaltwin",
    version="0.1.0",
    description="Generative Patient Digital Twins via Causal Intervention",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "networkx>=2.6.0",  # for DAG operations
        "causalml>=0.12.0",  # for causal methods
        "pygam>=0.8.0",  # generalized additive models
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "black>=21.0",
            "flake8>=3.9",
            "jupyter>=1.0",
        ],
    },
)
