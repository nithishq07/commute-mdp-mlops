import sys
import importlib.metadata

def get_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "Not installed"

def main():
    print("="*40)
    print("Environment Discovery & Tooling Lab")
    print("="*40)
    print(f"Python version: {sys.version.split(' ')[0]}")
    print(f"Python executable: {sys.executable}")
    print("-" * 40)
    
    packages = ["pandas", "numpy", "scikit-learn", "dvc", "mlflow"]
    for pkg in packages:
        print(f"{pkg}: {get_version(pkg)}")
        
    print("="*40)
    print("Ready to start MLOps adventures! 🚀")

if __name__ == "__main__":
    main()
