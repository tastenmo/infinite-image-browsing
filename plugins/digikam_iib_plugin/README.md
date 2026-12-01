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

## Local AI analysis

Install the optional models in IIB's Python environment:

```bash
poetry install --extras digikam --extras ai
```

In the digiKam browser, select images or choose **Analyze album**. Image
selections in IIB's browsing and search grids also offer **Analyze selected
images**. Select MUSIQ quality scoring, Florence-2 or JoyCaption captions and/or Florence-2
visual object labels, choose CUDA or CPU explicitly, and confirm the job. Album jobs
exclude subalbums unless requested. Completed tasks are skipped by default;
enable reprocessing to replace them. Jobs can be cancelled and interrupted or
failed jobs resumed. Progress and per-item errors are stored in IIB.
The IIB API must permit writes, and, when access control is enabled, image and
sidecar paths must be inside an IIB scanned/trusted root.

Results and model provenance are stored in IIB's database and user-data
exports. Object labels are searchable as `AI Object` tags, star proposals as
`AI Stars` tags, and individual case-folded caption words as `AI Caption` tags.
Existing saved results are tagged automatically; reprocessing replaces only the
corresponding AI tags. Existing digiKam
person names are metadata context, not identities recognized by the AI models.
For JoyCaption, digiKam subject tags, album path and person names are supplied
as per-image prompt context. For images with more than one known person, names,
face labels, and tags containing those names are omitted from the prompt to
avoid swapping identities. The model is asked to describe people anonymously;
if it nevertheless outputs a known person's name, the caption task fails and
can be retried. For a single known person, confirmed digiKam face regions are
included as positions in the oriented image. GPS coordinates from
the digiKam catalog, or embedded EXIF GPS when catalog coordinates are absent,
are resolved offline to the nearest known city, region and country and supplied
to the local model. This is approximate, not a street address or a guarantee
that the photo was taken in that locality; the prompt includes the distance to
the matched place. The packaged GeoNames dataset may be outdated, and location
names may appear in generated captions. Lookup does not transmit coordinates.
Face regions are hints, not identity verification: the model can still assign
a single person's name to the wrong subject.
The optional anatomy and artifact check is enabled by default and requests an
`ANATOMY_STATUS` line in the caption. This is a model-generated guess, not a
validated assessment; the model may omit or misformat it. It is stored as part
of the caption. If the model does not return a valid final status, the caption
item fails visibly and can be retried. Existing captions are skipped unless
reprocessing is selected.
Each image has one stored AI caption: selecting a different caption model
replaces it, while selecting the same model skips it unless reprocessing is
enabled. Existing human captions remain protected during sidecar merging.

JoyCaption Alpha Two uses 4-bit NF4 for the language model and bfloat16 for
the vision encoder on a CUDA GPU with bfloat16 support; CPU and automatic
offloading are not supported. Its first use downloads about
18 GB of original model weights, so allow adequate disk space and GPU memory.

Offline locality lookup uses the `reverse-geocode` package and its bundled
[GeoNames](https://www.geonames.org/) data
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Built with Llama. Use is subject to the
[Llama 3.1 Community License](https://huggingface.co/fancyfeast/llama-joycaption-alpha-two-hf-llava/blob/main/LLAMA_LICENSE)
and [acceptable-use policy](https://huggingface.co/fancyfeast/llama-joycaption-alpha-two-hf-llava/blob/main/LLAMA_USE_POLICY.md).
The pinned checkpoint is `fancyfeast/llama-joycaption-alpha-two-hf-llava`;
the similarly named `-hf-llm` model in the example is not publicly available.

The optional **Write XMP sidecars** setting is enabled by default and requires
`exiftool` on PATH. The confirmation shows the number of images, existing
sidecars, conflicts and the first 20 destinations. IIB preserves existing
captions, keywords and ratings, stores the AI caption and raw score separately,
and only fills a missing standard rating using the score proposal. Existing
digiKam tags and person names are retained as keywords, with person context
also stored separately in the sidecar. Missing/ambiguous sidecars and write
errors are recorded per image; completed database results remain available,
and failed writes can be resumed. IIB never modifies the source images or the
digiKam database.
Creating a new sidecar requires filesystem hard-link support to avoid replacing
a concurrently created file. Some S3/FUSE mounts do not support this; disable
sidecar writing for those images and retain their results in IIB's database.
IIB accepts ExifTool's specific recoverable MicrosoftPhoto namespace warning
and logs it; other metadata warnings and errors still prevent sidecar writes.

The proposed stars use inclusive score thresholds `0, 20, 40, 60, 80`:
scores below zero yield zero stars, and each threshold crossed adds one star.
An existing rating of zero is treated as an explicit rating, not as missing.

IIB checks for changes before replacing an existing sidecar, but external
applications do not share its lock: **close digiKam and other metadata editors
while writing**. A concurrent external edit in the narrow interval after the
check can be overwritten. digiKam must be configured to read sidecars and
rescan the affected images before it sees the new metadata.

Weights are downloaded on first use: MUSIQ's KonIQ checkpoint (about 104 MiB,
checksum-verified and loaded with PyTorch's weights-only mode) and the pinned
`florence-community/Florence-2-large` checkpoint (about 1.55 GB, MIT license,
native Transformers implementation with remote code disabled). The Florence
checkpoint is a continued-pretraining version, not identical to Microsoft's
original checkpoint. Images and person names are not uploaded. CUDA errors
are reported; the application does not silently switch to CPU.
