
"""
Zone Management Module for Sentinel AI.

Responsible for:
- Creating monitoring zones.
- Retrieving zones.
- Updating zone configurations.
- Deleting zones.
- Validating polygon coordinates.

Polygon coordinates are normalized between 0 and 1.
"""

import json
import uuid

from src import database as db


VALID_ZONE_TYPES = {
    "crowd",
    "clear_path",
    "restricted",
}


def validate_polygon(polygon):
    """
    Validate a polygon containing normalized coordinates.

    Example:
    [
        [0.1, 0.2],
        [0.8, 0.2],
        [0.8, 0.9],
        [0.1, 0.9]
    ]
    """

    if not isinstance(polygon, (list, tuple)):
        raise ValueError("Polygon must be a list of points.")

    if len(polygon) < 3:
        raise ValueError("A polygon must contain at least 3 points.")

    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each polygon point must contain x and y.")

        x, y = point

        if not isinstance(x, (int, float)) or isinstance(x, bool):
            raise ValueError("Invalid x coordinate.")

        if not isinstance(y, (int, float)) or isinstance(y, bool):
            raise ValueError("Invalid y coordinate.")

        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(
                "Polygon coordinates must be between 0 and 1."
            )

    return True


def create_zone(
    camera_id,
    name,
    zone_type,
    polygon,
    capacity_limit=0,
    occupancy_seconds=5,
):
    """Create a new monitoring zone."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Zone name cannot be empty.")

    if zone_type not in VALID_ZONE_TYPES:
        raise ValueError("Invalid zone type.")

    validate_polygon(polygon)

    if isinstance(capacity_limit, bool) or not isinstance(capacity_limit, int):
        raise ValueError("Capacity must be an integer.")

    if capacity_limit < 0:
        raise ValueError("Capacity cannot be negative.")

    if isinstance(occupancy_seconds, bool) or not isinstance(occupancy_seconds, int):
        raise ValueError("Occupancy duration must be an integer.")

    if occupancy_seconds < 1:
        raise ValueError("Occupancy duration must be at least 1 second.")

    camera = db.query_one(
        "SELECT id FROM cameras WHERE id = ?",
        (camera_id,),
    )

    if camera is None:
        raise ValueError(f"Camera '{camera_id}' does not exist.")

    zone_id = f"ZONE-{uuid.uuid4().hex[:12].upper()}"
    now = db.now_iso()

    db.execute(
        """
        INSERT INTO zones (
            id,
            camera_id,
            name,
            zone_type,
            polygon,
            capacity_limit,
            occupancy_seconds,
            enabled,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (
            zone_id,
            camera_id,
            name.strip(),
            zone_type,
            json.dumps(polygon),
            capacity_limit,
            occupancy_seconds,
            now,
            now,
        ),
    )

    return zone_id


def get_zone(zone_id):
    """Retrieve one zone by its ID."""

    row = db.query_one(
        "SELECT * FROM zones WHERE id = ?",
        (zone_id,),
    )

    if row is None:
        return None

    zone = dict(row)
    zone["polygon"] = json.loads(zone["polygon"])

    return zone


def get_zones_by_camera(camera_id):
    """Retrieve all zones belonging to a camera."""

    rows = db.query(
        """
        SELECT * FROM zones
        WHERE camera_id = ?
        ORDER BY created_at DESC
        """,
        (camera_id,),
    )

    zones = []

    for row in rows:
        zone = dict(row)
        zone["polygon"] = json.loads(zone["polygon"])
        zones.append(zone)

    return zones


def get_all_zones(enabled_only=False):
    """Retrieve all monitoring zones."""

    if enabled_only:
        rows = db.query(
            "SELECT * FROM zones WHERE enabled = 1 ORDER BY created_at DESC"
        )
    else:
        rows = db.query(
            "SELECT * FROM zones ORDER BY created_at DESC"
        )

    zones = []

    for row in rows:
        zone = dict(row)
        zone["polygon"] = json.loads(zone["polygon"])
        zones.append(zone)

    return zones


def update_zone(zone_id, **changes):
    """Update supported zone properties."""

    allowed_fields = {
        "name",
        "zone_type",
        "polygon",
        "capacity_limit",
        "occupancy_seconds",
        "enabled",
    }

    if not changes:
        raise ValueError("No changes provided.")

    unknown = set(changes) - allowed_fields

    if unknown:
        raise ValueError(
            f"Unsupported fields: {', '.join(sorted(unknown))}"
        )

    if "name" in changes:
        if not isinstance(changes["name"], str) or not changes["name"].strip():
            raise ValueError("Zone name cannot be empty.")
        changes["name"] = changes["name"].strip()

    if "zone_type" in changes:
        if changes["zone_type"] not in VALID_ZONE_TYPES:
            raise ValueError("Invalid zone type.")

    if "polygon" in changes:
        validate_polygon(changes["polygon"])
        changes["polygon"] = json.dumps(changes["polygon"])

    if "capacity_limit" in changes:
        value = changes["capacity_limit"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Capacity must be a non-negative integer.")

    if "occupancy_seconds" in changes:
        value = changes["occupancy_seconds"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Occupancy duration must be a positive integer.")

    if "enabled" in changes:
        if changes["enabled"] not in (0, 1, True, False):
            raise ValueError("Enabled must be True or False.")

        changes["enabled"] = int(changes["enabled"])

    assignments = []
    values = []

    for field, value in changes.items():
        assignments.append(f"{field} = ?")
        values.append(value)

    assignments.append("updated_at = ?")
    values.append(db.now_iso())
    values.append(zone_id)

    updated = db.execute(
        f"""
        UPDATE zones
        SET {", ".join(assignments)}
        WHERE id = ?
        """,
        tuple(values),
    )

    return updated


def delete_zone(zone_id):
    """Delete a monitoring zone."""

    return db.execute(
        "DELETE FROM zones WHERE id = ?",
        (zone_id,),
    )
