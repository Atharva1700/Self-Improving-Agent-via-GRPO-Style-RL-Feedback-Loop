from setuptools import setup, find_packages

setup(
    name="grpo_agent",
    version="1.0.0",
    description="Self-Improving Agent via GRPO-Style RL Feedback Loop",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "openai>=1.30.0",
        "langchain>=0.2.0",
        "langchain-openai>=0.1.0",
        "mlflow>=2.13.0",
        "numpy>=1.26.0",
        "pyyaml>=6.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pytest>=8.0.0",
        "tqdm>=4.66.0",
        "tenacity>=8.3.0",
        "python-dotenv>=1.0.0",
        "scipy>=1.13.0",
        "pandas>=2.2.0",
    ],
    entry_points={
        "console_scripts": [
            "grpo-train=scripts.train:main",
            "grpo-eval=scripts.evaluate:main",
        ],
    },
)
