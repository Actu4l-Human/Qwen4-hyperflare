"""Local still-image conversion inside media_worker. Pixel ceilings match Qwen4 vision graphs."""
import base64
import io

from PIL import Image, ImageChops, ImageOps

from vision_budget import fit


PIXELS = {'low': 256 * 1024, 'auto': 1024 * 1024, 'high': 4 * 1024 * 1024}
FORMATS = ('PNG', 'JPEG', 'WEBP', 'GIF')


def preload():
    # Register just the supported codecs before the worker drops file access.
    # Pillow loads copy on the first GIF frame and TIFF for EXIF orientation.
    import copy  # noqa: F401
    from PIL import (GifImagePlugin, JpegImagePlugin, MpoImagePlugin, PngImagePlugin,
                     TiffImagePlugin, WebPImagePlugin)  # noqa: F401
    Image.MAX_IMAGE_PIXELS = 40_000_000
    # EXIF and palette conversion may load these codecs lazily.
    for encoding in ('latin-1', 'utf-16-be', 'utf-16-le'):
        ''.encode(encoding)


def _gray16(image):
    # A direct RGB conversion would saturate all samples above 255. Apply a
    # PNG transparency key before reducing depth: nearby samples can coalesce.
    samples = image.convert('I')
    key = image.info.get('transparency')
    if isinstance(key, int):
        above = samples.point(lambda v: v - key).convert('L')
        below = samples.point(lambda v: key - v).convert('L')
        matches = ImageChops.add(above, below).point([255] + [0] * 255)
        samples.paste(65535, mask=matches)
    gray = samples.point(lambda v: (v + 128) / 257).convert('L')
    gray.info.clear()
    return gray


def process(data, *, detail='auto', mime=None):
    with Image.open(io.BytesIO(data), formats=FORMATS) as source:
        w, h = source.size
        # Multi-picture camera JPEGs can include a preview or gain map. Send
        # their primary still, not the auxiliary images or an animation.
        kind = 'JPEG' if source.format == 'MPO' else source.format
        if (kind not in FORMATS or (mime and mime != Image.MIME[kind]) or
                (kind != 'JPEG' and getattr(source, 'is_animated', False)) or w * h > Image.MAX_IMAGE_PIXELS or
                max(w, h) > 16384 or max(w, h) > 100 * min(w, h)):
            raise ValueError('unsupported image')
        target = fit(w, h, PIXELS[detail], align=True)
        if kind == 'JPEG':
            source.draft('RGB', target)
        unoriented = source.size
        ImageOps.exif_transpose(source, in_place=True)
        size = target if source.size == unoriented else target[::-1]
        image = _gray16(source) if source.mode in ('I', 'I;16', 'I;16L', 'I;16B') else source
        if image.has_transparency_data:
            rgba = image.convert('RGBA')
            image = Image.new('RGB', image.size, 'white')
            image.paste(rgba, mask=rgba.getchannel('A'))
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0)
        elif image is source:
            # Saving an ImageFile consults the working directory even for a
            # BytesIO target. Detach only if no conversion already did so.
            image = image.copy()
        image.info.clear()
        output = io.BytesIO()
        if kind == 'JPEG':
            image.save(output, 'JPEG', quality=92)
        else:
            image.save(output, 'PNG', compress_level=2)
        return {'mime': 'image/jpeg' if kind == 'JPEG' else 'image/png',
                'data': base64.b64encode(output.getbuffer()).decode('ascii')}
