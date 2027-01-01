"""Add VAIL to the nginx portal without modifying any proxy routes."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

PORTAL = Path('/var/www/portal/index.html')
LINK = '<a href="/light/"><b>VAIL</b><small>Staircase lighting, energy &amp; activity</small></a>'


def install(path):
    content = path.read_text()
    if LINK in content:
        return
    target = '<a href="/light/status">'
    if content.count(target) != 1:
        raise ValueError("Expected a single Light Sensor link in the Home Server menu")
    updated = content.replace(target, LINK + '\n' + target)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        tmp.write(updated)
        os.fchmod(tmp.fileno(), path.stat().st_mode & 0o777)
    os.replace(tmp.name, path)


if __name__ == "__main__":
    install(PORTAL)
