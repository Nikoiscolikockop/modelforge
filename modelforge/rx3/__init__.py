"""ModelForge RX3 package: DDS textures, binary RX3 container, recipes.

* :mod:`modelforge.rx3.dds` -- uncompressed BGRA8 DDS writer/reader;
* :mod:`modelforge.rx3.package` -- the RX3 binary container (save/load and
  extraction to ``.obj`` / ``.dds`` / ``manifest.xml``);
* :mod:`modelforge.rx3.recipes` -- ready-made game assets (player kit,
  stadium banner).
"""

from .dds import DDSReader, DDSWriter, dds_bytes_from_rows
from .package import RX3Package
from .recipes import make_player_kit, make_stadium_banner

__all__ = [
    'DDSReader',
    'DDSWriter',
    'dds_bytes_from_rows',
    'RX3Package',
    'make_player_kit',
    'make_stadium_banner',
]
