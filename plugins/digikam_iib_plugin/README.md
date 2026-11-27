# digiKam metadata integration

IIB includes a live digiKam browser for browsing catalog folders, searching
image names and digiKam metadata, and viewing metadata on demand. Configure the
path to `digikam4.db` in **Settings → digiKam catalog**, then open
**Browse digiKam catalog** from the IIB start page. Albums are also available
from the start page's Walk and Normal/Fixed browsing lists. Install the
optional dependency below in the Python environment used by IIB first. The
browser opens the catalog in SQLite read-only mode.

This optional integration reads an existing digiKam SQLite core database,
indexes locally available catalog media in IIB, and adds digiKam metadata and
tags. It never writes to the digiKam database or changes the images or their
generation metadata.

Install the optional dependency in the Python environment used by IIB:

```bash
poetry install --extras digikam
# Without Poetry: pip install 'digikam-db>=0.3.5,<0.4'
```

Use **Refresh from digiKam** in **Settings → digiKam catalog** to index
locally available catalog media and import metadata and tags into IIB.
Alternatively, from the IIB repository root, run:

```bash
poetry run python -m plugins.digikam_iib_plugin /path/to/digikam4.db
```

Use `--iib-db /path/to/iib.db` if IIB uses a different database. If digiKam's
album root cannot be resolved on this machine, supply its numeric ID and
local path with `--root 1=/path/to/collection`; repeat `--root` for other
roots. The digiKam database is opened in SQLite read-only mode.

Refresh again after changing the digiKam catalog or rebuilding the IIB index.
Refresh adds supported media files with paths available on this computer,
then replaces only digiKam metadata and digiKam-prefixed tags, without
touching IIB's other tags. Catalog records without locally available paths
cannot be added. The command reports how many files it added and how many
indexed images matched. Reload IIB's tag search after refreshing. IIB indexes
new files with its normal generation-metadata parser; digiKam data supplements
that metadata rather than replacing it.

The tag search includes digiKam tags, people, albums, ratings, and color and
pick labels. All titles and captions, face records and rectangle coordinates
are available as JSON under **digiKam** in the image's EXIF browser. Face
coordinates are digiKam's stored pixel rectangles; this does not draw
overlays or perform face recognition. Existing generation information is
preserved. digiKam-db supports the core catalog; the separate face recognition
database is not used.
