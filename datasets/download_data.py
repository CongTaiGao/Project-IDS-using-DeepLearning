import hashlib
import os
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


url = "https://dataverse.harvard.edu/api/access/datafile/6319496"
dst = Path(__file__).resolve().parent / "data_capec_multilabel.csv"

def file_md5(path):
    digest = hashlib.md5()
    with path.open("rb") as file:
        while block := file.read(1024*1024):
            digest.update(block)
    return digest.hexdigest()


def main():
    if dst.exists():
        print(f"Dataset already exists and matches the original: {dst}")
        return


    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    temporary_path = None
    try:
        print("Downloading SR-BH 2020 from Harvard Dataverse...")
        with urlopen(request, timeout=60) as response:
            fd, name = tempfile.mkstemp(prefix=".srbh_", suffix=".part", dir=dst.parent)
            temporary_path = Path(name)
            with os.fdopen(fd, "wb") as file:
                while block := response.read(1024*1024):
                    file.write(block)

        temporary_path.replace(dst)
        print(f"Download complete: {dst}")
    except (URLError, OSError) as error:
        raise SystemExit(f"Download failed: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
