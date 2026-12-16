
import pytest

from src import database as db
from src import zone_manager as zm


@pytest.fixture
def test_camera():
    """Create a camera for zone tests."""

    db.execute(
        """
        INSERT INTO cameras (
            id, name, kind, source, location, enabled, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "CAM-TEST",
            "Test Camera",
            "webcam",
            "0",
            "Test Location",
            1,
            db.now_iso(),
        ),
    )

    return "CAM-TEST"


def test_create_and_retrieve_zone(test_camera):

    polygon = [
        [0.1, 0.2],
        [0.8, 0.2],
        [0.8, 0.9],
        [0.1, 0.9],
    ]

    zone_id = zm.create_zone(
        camera_id=test_camera,
        name="Main Entrance",
        zone_type="crowd",
        polygon=polygon,
        capacity_limit=20,
        occupancy_seconds=5,
    )

    zone = zm.get_zone(zone_id)

    assert zone is not None
    assert zone["name"] == "Main Entrance"
    assert zone["zone_type"] == "crowd"
    assert zone["capacity_limit"] == 20
    assert zone["polygon"] == polygon


def test_update_zone(test_camera):

    zone_id = zm.create_zone(
        test_camera,
        "Entrance",
        "crowd",
        [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
        10,
    )

    zm.update_zone(
        zone_id,
        name="Updated Entrance",
        capacity_limit=25,
    )

    zone = zm.get_zone(zone_id)

    assert zone["name"] == "Updated Entrance"
    assert zone["capacity_limit"] == 25


def test_delete_zone(test_camera):

    zone_id = zm.create_zone(
        test_camera,
        "Exit",
        "clear_path",
        [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
    )

    zm.delete_zone(zone_id)

    assert zm.get_zone(zone_id) is None


def test_invalid_polygon():

    with pytest.raises(ValueError):
        zm.validate_polygon([
            [0.1, 0.2],
            [0.8, 0.2],
        ])


def test_invalid_zone_type(test_camera):

    with pytest.raises(ValueError):
        zm.create_zone(
            test_camera,
            "Invalid Zone",
            "unknown",
            [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
        )


def test_zone_requires_existing_camera():

    with pytest.raises(ValueError):
        zm.create_zone(
            "UNKNOWN-CAMERA",
            "Test Zone",
            "crowd",
            [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
        )
