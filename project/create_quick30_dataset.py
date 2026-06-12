from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
source = root / 'dataset_by_writer'
dest = root / 'dataset_quick30'
selection = {
    'a02': 15,
    'a03': 7,
    'b02': 6,
    'd03': 2,
}

if dest.exists():
    shutil.rmtree(dest)
dest.mkdir(parents=True, exist_ok=True)

for writer, count in selection.items():
    src_dir = source / writer
    dst_dir = dest / writer
    dst_dir.mkdir(parents=True, exist_ok=True)
    images = sorted([p for p in src_dir.iterdir() if p.is_file()])[:count]
    if len(images) < count:
        raise SystemExit(f'Not enough images in {writer} ({len(images)}/{count})')
    for img in images:
        shutil.copy2(img, dst_dir / img.name)

print('Created subset dataset at', dest)
print('Folders and counts:')
for p in sorted(dest.iterdir()):
    if p.is_dir():
        print(p.name, len([f for f in p.iterdir() if f.is_file()]))
