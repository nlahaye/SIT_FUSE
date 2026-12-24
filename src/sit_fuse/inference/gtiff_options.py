"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Default GeoTIFF creation options for SIT-FUSE outputs (lossless compression, tiles, predictor). No heavy imports,
so writers and the recompress tool share it.
"""


DEFAULT_GTIFF_COMPRESS = "DEFLATE"


def gtiff_options(compress=DEFAULT_GTIFF_COMPRESS, floating=True, level=None):
    """
    GDAL GTiff creation options: tiled, compressed (lossless) with a predictor, BIGTIFF when needed.
    compress: DEFLATE (default) | ZSTD | LZW | NONE / None / "" (uncompressed). floating: predictor 3 (floating
    point) instead of 2 (integer). DEFLATE / ZSTD level defaults to GDAL's (6 / 9).
    """
    opts = ["BIGTIFF=IF_SAFER"]
    c = str(compress or "NONE").upper()
    if c in ("NONE", "FALSE", "0"):
        return opts
    opts += ["COMPRESS=%s" % c, "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"]
    if c in ("DEFLATE", "ZSTD", "LZW", "LZMA"):
        opts.append("PREDICTOR=%d" % (3 if floating else 2))
    if level is not None and c in ("DEFLATE", "ZSTD"):
        opts.append(("ZLEVEL=%d" if c == "DEFLATE" else "ZSTD_LEVEL=%d") % int(level))
    return opts
