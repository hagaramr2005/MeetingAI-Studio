# Run in the old Colab notebook after the 60/60 inventory succeeds.
from meetingai.config import DATA
from pathlib import Path
import zipfile
output = Path('/content/drive/MyDrive/ami_transfer.zip')
with zipfile.ZipFile(output, 'w', zipfile.ZIP_STORED) as z:
    for folder in ('audio', 'annotations'):
        for file in (DATA / folder).rglob('*'):
            if file.is_file() and file.suffix in ('.wav', '.xml'):
                z.write(file, file.relative_to(DATA))
    for name in ('ami_public_manual_1.6.2.zip', 'mirror_provenance.json'):
        file = DATA / name
        if file.exists():
            z.write(file, name)
print(output, output.stat().st_size, 'bytes')
