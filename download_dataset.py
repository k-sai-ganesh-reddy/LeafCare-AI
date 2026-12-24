from pathlib import Path
import subprocess, shutil
ROOT=Path(__file__).resolve().parent
source=ROOT/'plantvillage-source'
if not source.exists():
    subprocess.run(['git','clone','--depth','1','https://github.com/spMohanty/PlantVillage-Dataset.git',str(source)],check=True)
color=source/'raw'/'color'
if not color.is_dir(): raise RuntimeError('Expected raw/color in dataset repository')
for folder in color.iterdir():
    if folder.is_dir(): shutil.copytree(folder,ROOT/'dataset'/folder.name,dirs_exist_ok=True)
print('Dataset ready:',len(list((ROOT/'dataset').glob('*/*.JPG'))),'uppercase JPG files; other extensions also supported')
