import runpy
from pathlib import Path

from setuptools import setup, find_namespace_packages

version_file = Path(__file__).resolve().parent / "aqme" / "_version.py"
version = runpy.run_path(str(version_file))["AQME_VERSION"]
setup(
    name="aqme",
    packages=find_namespace_packages(
        include=["aqme", "aqme.*"],
        exclude=["*.__pycache__", "*.__pycache__.*"],
    ),
    package_data={"aqme.templates": ["*.csv", "*.sdf"]},
    version=version,
    license_expression="MIT",
    license_files=["LICENSE"],
    description="Automated Quantum Mechanical Environments",
    long_description="Documentation in Read The Docs: https://aqme.readthedocs.io",
    long_description_content_type="text/markdown",
    author="Juan V. Alegre Requena",
    author_email="jv.alegre@csic.es",
    keywords=[
        "workflows",
        "computational chemistry",
        "conformational sampling",
        "cheminformatics",
        "quantum mechanics",
        "DFT",
        "automated",
    ],
    url="https://github.com/TheAlegreGroup/aqme",
    download_url=f"https://github.com/TheAlegreGroup/aqme/archive/refs/tags/{version}.tar.gz",
    classifiers=[
        "Development Status :: 5 - Production/Stable",  # Chose either "3 - Alpha", "4 - Beta" or "5 - Production/Stable" as the current state of your package
        "Intended Audience :: Developers",  # Define that your audience are developers
        "Topic :: Software Development :: Build Tools",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
        "Programming Language :: Python :: 3.16",
    ],
    install_requires=[
        "PyYAML==6.0.4",
        "pandas==3.1.2",
        "progress==1.6.1",
        "numpy==2.5.5",
        "rdkit==2026.9.3",
        "cclib==1.8.1",
        "cffi==2.1.1",
        "morfeus-ml==0.8.0",
        "ase==3.28.0",
    ],
    python_requires=">=3.14",
    include_package_data=True,
)
