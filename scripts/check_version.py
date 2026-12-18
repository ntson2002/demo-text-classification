#!/usr/bin/env python3
"""
Script to check installed package versions and update requirements.txt

Chạy bằng đúng Python của kernel đang dùng cho các notebook:
    python scripts/check_version.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# List of packages to check
packages = [
    # Hugging Face / deep learning (Lab1.4, Lab1.5, Lab2.2–2.4)
    'transformers',
    'datasets',
    'accelerate',
    'torch',
    'evaluate',
    'seqeval',
    # Classical ML (Lab1.1–1.3, Lab2.1)
    'scikit-learn',
    'sklearn-crfsuite',
    'nltk',
    'numpy',
    'pandas',
    'matplotlib',
    # LLM qua API (Lab1.6–1.8, Lab2.5, Lab3.1)
    'openai',
    'pydantic',
    'python-dotenv',
    'requests',
    'tqdm',
    # jev-demo
    'flask',
]

def get_package_version(package_name):
    """Get the installed version of a package"""
    try:
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'show', package_name],
            capture_output=True,
            text=True,
            check=True
        )
        
        for line in result.stdout.split('\n'):
            if line.startswith('Version:'):
                return line.split(':', 1)[1].strip()
        return None
    except subprocess.CalledProcessError:
        return None

def main():
    print("Checking installed package versions...\n")
    
    requirements = []
    
    for package in packages:
        version = get_package_version(package)
        if version:
            print(f"✓ {package}: {version}")
            requirements.append(f"{package}=={version}")
        else:
            print(f"✗ {package}: Not installed")
            requirements.append(package)   # chưa cài: ghi tên, không ghim phiên bản
    
    # Write to requirements.txt
    output_file = ROOT / 'requirements.txt'
    with open(output_file, 'w') as f:
        f.write('\n'.join(requirements))
        f.write('\n')
    
    print(f"\n✓ Requirements saved to {output_file}")
    print("\nContents of requirements.txt:")
    print("-" * 40)
    with open(output_file, 'r') as f:
        print(f.read())

if __name__ == "__main__":
    main()