"""
Read the phone's gravity direction from iPhone photo metadata.

iPhones store the accelerometer reading at capture time in Apple's MakerNote (tag 0x0008, three
signed rationals in units of g). The reading is in the phone's own axes: x toward the right edge
and y toward the top edge of the phone held upright in portrait, z out of the screen. It points
in the direction of gravity. Both HEIC files and the JPEGs iOS makes from them on upload keep it.
"""

import struct

import numpy as np
from PIL import Image

APPLE_MAKER_NOTE = b"Apple iOS\0"
EXIF_IFD = 0x8769
MAKER_NOTE_TAG = 0x927C
ACCELERATION_TAG = 0x0008
SIGNED_RATIONAL = 10
# A photo taken while the phone was moving reads far from 1 g; it can't tell where down is.
ACCELERATION_RANGE_G = (0.8, 1.2)
# Below this in-plane share the phone pointed almost straight up or down, so the photo's
# upright orientation, and with it the image axes, are ambiguous.
MIN_IN_PLANE_SHARE = 0.3


def apple_acceleration(maker_note: bytes) -> list[float] | None:
    """
    Read the acceleration vector from Apple MakerNote bytes.

    Args:
        maker_note (bytes): the raw EXIF MakerNote value.

    Returns:
        list[float] | None: the x, y, z reading in g, or None when the note has none or is malformed.
    """
    if not isinstance(maker_note, bytes) or not maker_note.startswith(APPLE_MAKER_NOTE):
        return None
    try:
        # Header: signature (10 bytes), version (2), byte order (2), then an IFD whose offsets
        # count from the start of the MakerNote.
        order = ">" if maker_note[12:14] == b"MM" else "<"
        count = struct.unpack_from(order + "H", maker_note, 14)[0]
        for index in range(count):
            tag, kind, number, offset = struct.unpack_from(order + "HHII", maker_note, 16 + 12 * index)
            if tag == ACCELERATION_TAG and kind == SIGNED_RATIONAL and number == 3:
                values = struct.unpack_from(order + "6i", maker_note, offset)
                if 0 in values[1::2]:
                    return None
                return [values[i] / values[i + 1] for i in range(0, 6, 2)]
    except struct.error:
        return None
    return None


def photo_acceleration(image: Image.Image) -> list[float] | None:
    """
    Read the Apple acceleration vector of an opened photo, HEIC or JPEG.

    Args:
        image (Image.Image): the photo as opened by Pillow, before any transposition.

    Returns:
        list[float] | None: the reading in g, or None when the photo has none.
    """
    try:
        maker_note = image.getexif().get_ifd(EXIF_IFD).get(MAKER_NOTE_TAG)
    except Exception:  # Damaged EXIF must not stop a capture.
        return None
    return apple_acceleration(maker_note) if maker_note else None


def gravity_in_image(acceleration: list[float], width: int, height: int) -> list[float] | None:
    """
    Express an Apple acceleration reading in the camera axes of the upright photo.

    The camera axes are COLMAP's: x to the right of the image, y down, z along the view. The back
    camera looks out of the phone's back, so in portrait x = phone x, y = -phone y, z = -phone z.
    iOS saves photos upright for the way the phone was held, which is a quarter turn of that
    mapping; the turn is the one that makes gravity point down the image. A quarter turn must
    agree with the image shape: landscape for an odd number of quarter turns.

    Args:
        acceleration (list[float]): the reading in the phone's axes, in g.
        width (int): the upright image width in pixels.
        height (int): the upright image height in pixels.

    Returns:
        list[float] | None: unit gravity in camera axes, or None when it can't be trusted.
    """
    vector = np.asarray(acceleration, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        return None
    magnitude = float(np.linalg.norm(vector))
    if not ACCELERATION_RANGE_G[0] <= magnitude <= ACCELERATION_RANGE_G[1]:
        return None
    x, y, z = vector[0], -vector[1], -vector[2]
    if np.hypot(x, y) < MIN_IN_PLANE_SHARE * magnitude:
        return None
    turns = [(x, y, False), (-y, x, True), (-x, -y, False), (y, -x, True)]
    image_x, image_y, quarter = max(turns, key=lambda turn: turn[1])
    if width != height and quarter != (width > height):
        return None
    gravity = np.array([image_x, image_y, z]) / magnitude
    return (gravity / np.linalg.norm(gravity)).tolist()


def photo_gravity(image: Image.Image, upright_size: tuple[int, int]) -> list[float] | None:
    """
    Read a photo's gravity direction in the camera axes of its upright version.

    Args:
        image (Image.Image): the photo as opened by Pillow, before any transposition.
        upright_size (tuple[int, int]): width and height after applying the EXIF orientation.

    Returns:
        list[float] | None: unit gravity in camera axes, or None when the photo has no usable reading.
    """
    acceleration = photo_acceleration(image)
    return gravity_in_image(acceleration, *upright_size) if acceleration else None
