"""Time-bounded tile filtering for offline replay on a measured rectangular grid."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SearchScope:
    allowed: frozenset[str]
    reason: str
    anchor: str | None = None
    age_s: float | None = None
    travel_budget_m: float | None = None
    anchor_xy_m: tuple[float, float] | None = None


class GridMotionPrior:
    """Constrain eligible cells using a confirmed cell and the time since it was seen."""

    def __init__(self, points, *, max_speed_mps, max_anchor_age_s=3.0, margin_m=.25):
        for label, value in [('speed', max_speed_mps), ('anchor age', max_anchor_age_s), ('margin', margin_m)]:
            if not math.isfinite(value) or value < 0 or (label != 'margin' and value == 0):
                raise ValueError('Use positive finite speed and anchor age and a finite nonnegative margin.')
        self.points = {key: (float(position[0]), float(position[1])) for key, position in points.items()}
        if not all(math.isfinite(value) for point in self.points.values() for value in point):
            raise ValueError('Grid centres must be finite.')
        axes = [sorted({point[axis] for point in self.points.values()}) for axis in (0, 1)]
        if (any(len(axis) < 2 for axis in axes) or len(self.points) != len(axes[0])*len(axes[1])
                or len(set(self.points.values())) != len(self.points)):
            raise ValueError('Provide one centre for every cell of a rectangular grid with at least two rows and columns.')
        spacing = []
        for axis in axes:
            step = (axis[-1]-axis[0])/(len(axis)-1)
            if not all(math.isclose(right-left, step, rel_tol=1e-5) for left, right in zip(axis, axis[1:])):
                raise ValueError('The grid prior requires evenly spaced centres along each axis.')
            spacing.append(step)
        self.spacing = tuple(spacing)
        self.cells = frozenset(self.points)
        self.max_speed_mps = max_speed_mps
        self.max_anchor_age_s = max_anchor_age_s
        self.margin_m = margin_m
        self.anchor = None
        self.pending = None
        self.last_timestamp = None

    def nearest_cell(self, xy):
        """Return the cell containing a measured camera XY, if it is inside the grid."""
        if len(xy) != 2 or not all(math.isfinite(value) for value in xy):
            return None
        cell = min(self.points, key=lambda key: math.dist(xy, self.points[key]))
        centre = self.points[cell]
        if any(abs(value-reference) > step/2 for value, reference, step in zip(xy, centre, self.spacing)):
            return None
        return cell

    def cell_gap(self, first, second):
        # The closest points in two adjacent cells can touch at an edge or a corner.
        # Using the centres' separation would reject valid transitions near those boundaries.
        x, y = self.points[first]
        other_x, other_y = self.points[second]
        return math.hypot(max(0., abs(x-other_x)-self.spacing[0]),
                          max(0., abs(y-other_y)-self.spacing[1]))

    def point_gap(self, xy, cell):
        x, y = xy
        other_x, other_y = self.points[cell]
        return math.hypot(max(0., abs(x-other_x)-self.spacing[0]/2),
                          max(0., abs(y-other_y)-self.spacing[1]/2))

    def start_at(self, cell, timestamp, xy=None):
        """Seed a replay with a start cell that was independently confirmed."""
        if cell not in self.cells or not math.isfinite(timestamp):
            raise ValueError('The start must be a declared cell at a finite timestamp.')
        if xy is not None and self.nearest_cell(xy) != cell:
            raise ValueError('The measured start XY must fall in the declared start cell.')
        self.anchor = (cell, timestamp, tuple(xy) if xy is not None else None)
        self.pending = None
        self.last_timestamp = timestamp

    def scope(self, timestamp):
        if not math.isfinite(timestamp):
            raise ValueError('Grid search needs a finite frame timestamp.')
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            return SearchScope(self.cells, 'timestamp_reset')
        if self.anchor is None:
            return SearchScope(self.cells, 'no_confirmed_cell')
        cell, old, xy = self.anchor
        age = timestamp-old
        if age >= self.max_anchor_age_s:
            return SearchScope(self.cells, 'anchor_expired', cell, age)
        budget = self.max_speed_mps*age+self.margin_m
        allowed = frozenset(key for key in self.cells
                            if (self.point_gap(xy, key) if xy is not None else self.cell_gap(cell, key)) <= budget)
        reason = 'motion_bounded' if allowed != self.cells else 'all_cells_reachable'
        return SearchScope(allowed, reason, cell, age, budget, xy)

    def observe(self, cell, timestamp, xy=None):
        """Ingest a verified observation. Two consecutive observations establish a new anchor."""
        if xy is not None and (cell is None or self.nearest_cell(xy) != cell):
            raise ValueError('A measured camera position must agree with its cell.')
        scope = self.scope(timestamp)
        if scope.reason in ('timestamp_reset', 'anchor_expired'):
            self.anchor = self.pending = None
        self.last_timestamp = timestamp
        if cell not in scope.allowed:
            self.pending = None
            return
        if self.anchor and self.anchor[0] == cell:
            # A coarse marker match cannot refresh the time of a precise camera position.
            if xy is not None or self.anchor[2] is None:
                self.anchor = (cell, timestamp, tuple(xy) if xy is not None else None)
            self.pending = None
            return
        if self.pending:
            previous, time = self.pending
            if previous == cell and 0 < timestamp-time < min(2., self.max_anchor_age_s):
                self.anchor = (cell, timestamp, tuple(xy) if xy is not None else None)
                self.pending = None
                return
        self.pending = (cell, timestamp)
