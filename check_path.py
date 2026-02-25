import os
import kagglehub

path = kagglehub.dataset_download("shivamardeshna/real-and-fake-images-dataset-for-image-forensics")
print("Path:", path)

# See exact folder names
for root, dirs, files in os.walk(path):
    level = root.replace(path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    if level < 3:
        for f in files[:2]:
            print(f"{indent}  {f}")