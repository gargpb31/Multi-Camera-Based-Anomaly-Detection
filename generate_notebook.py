import os
import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Offline HSTforU Training (ShanghaiTech)\n",
        "This notebook contains the **entire source code** injected securely without relying on `git clone`, ensuring no broken github imports or dependency updates."
      ]
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 4
}

dirs_to_make = set()
files_to_write = []

for root, dirs, files in os.walk('HSTforU'):
    if '__pycache__' in root or '.idea' in root:
        continue
    for f in files:
        if f.endswith('.py') or f.endswith('.txt') or f.endswith('.yaml'):
            filepath = os.path.join(root, f)
            dirs_to_make.add(root.replace('\\', '/'))
            
            # Read
            with open(filepath, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Write
            unix_path = filepath.replace('\\', '/')
            files_to_write.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "source": [f"%%writefile {unix_path}\n"] + [line + '\n' for line in content.split('\n')]
            })

mkdir_source = ["import os\n"] + [f"os.makedirs('{d}', exist_ok=True)\n" for d in dirs_to_make]
notebook["cells"].append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": mkdir_source
})

notebook["cells"].extend(files_to_write)

notebook["cells"].extend([
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Training Execution\n",
        "Add your dataset setup code here, then run the cell below to trigger the model."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "!pip install mmcv==1.7.1 yacs timm gdown\n",
        "!pip install -q kaggle\n",
        "\n",
        "import os\n",
        "os.chdir('HSTforU')\n",
        "\n",
        "# !kaggle datasets download -d jyt109/shanghaitech\n",
        "# !unzip -q shanghaitech.zip -d datasets/shanghaitech/\n",
        "\n",
        "!python -m torch.distributed.launch --nproc_per_node 1 --master_port 12345 train.py --cfg configs/scripts/shanghaitech.yaml"
      ]
    }
])

with open('train_colab_shanghaitech_offline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)
print("Notebook generated successfully!")
