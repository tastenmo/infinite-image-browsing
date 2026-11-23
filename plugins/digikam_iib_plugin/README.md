# digiKam metadata integration

This optional integration reads an existing digiKam SQLite core database and
adds its metadata to images already indexed by IIB. It never writes to the
digiKam database or changes the images or their generation metadata.

Install the optional dependency in the Python environment used by IIB:

```bash
poetry install --extras digikam
# Without Poetry: pip install 'digikam-db>=0.3.5,<0.4'
```

First add and index the image folders in IIB. Then, from the IIB repository
root, run:

```bash
poetry run python -m plugins.digikam_iib_plugin /path/to/digikam4.db
```

Use `--iib-db /path/to/iib.db` if IIB uses a different database. If digiKam's
album root cannot be resolved on this machine, supply its numeric ID and
local path with `--root 1=/path/to/collection`; repeat `--root` for other
roots. The digiKam database is opened in SQLite read-only mode.

Refresh again after changing the digiKam catalog or rebuilding the IIB index.
Refresh replaces only digiKam metadata and digiKam-prefixed tags, without
touching IIB's other tags. The command reports matched and indexed image
counts; unmatched images are omitted. If nothing matches, it fails without
replacing the previous data. Reload IIB's tag search after refreshing. Changes
to image files or paths can require another refresh after IIB reindexes them.

The tag search includes digiKam tags, people, albums, ratings, and color and
pick labels. All titles and captions, face records and rectangle coordinates
are available as JSON under **digiKam** in the image's EXIF browser. Face
coordinates are digiKam's stored pixel rectangles; this does not draw
overlays or perform face recognition. Existing generation information is
preserved. digiKam-db supports the core catalog; the separate face recognition
database is not used.
