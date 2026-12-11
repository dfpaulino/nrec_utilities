import cv2
import numpy as np
import pytest

from nrec_utils.occlusions.waterdrop_occlusion import WaterDrop

H, W = 480, 720


@pytest.fixture
def image():
    """Mock BGR image: H x W x 3, uint8, random pixel values."""
    rng = np.random.default_rng(seed=0)
    return rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)


# ------------------------------------------------------------------------- Smoke


@pytest.fixture
def occlusion():
    return WaterDrop(occ_factor=0.2)


def test_occ_name(occlusion):
    assert occlusion.get_occ_name() == "waterdrop"


@pytest.mark.parametrize("occ_factor", [0.1, 0.2, 0.3])
def test_output_shape_and_dtype(image, occ_factor):
    result = WaterDrop(occ_factor=occ_factor).generate_occluded_image(image)

    assert isinstance(result, np.ndarray)
    assert result.shape == (H, W, 3)
    assert result.dtype == np.uint8


def test_same_seed_gives_same_output(occlusion, image):
    first = occlusion.generate_occluded_image(image, seed=42)
    second = occlusion.generate_occluded_image(image, seed=42)

    np.testing.assert_array_equal(first, second)


def test_input_image_is_not_modified(occlusion, image):
    original = image.copy()

    occlusion.generate_occluded_image(image)

    np.testing.assert_array_equal(image, original)
