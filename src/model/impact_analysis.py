from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd

FeetPerMile = 5280
SecondsPerMinute = 60
MinutesPerHour = 60


@dataclass(frozen=True)
class BoundingBox:
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

    def contains(self, lat: float, lon: float) -> bool:
        return self.min_lat <= lat <= self.max_lat and self.min_lon <= lon <= self.max_lon


@dataclass(frozen=True)
class OdImpact:
    origin: str
    destination: str
    base_distance: float
    base_time: float
    new_distance: float
    new_time: float

    @property
    def delta_miles(self) -> float:
        return (self.new_distance - self.base_distance) / FeetPerMile

    @property
    def delta_minutes(self) -> float:
        return (self.new_time - self.base_time) / SecondsPerMinute


def sample_nodes_by_bbox(
    nodes_drive: pd.DataFrame,
    south_bbox: BoundingBox,
    north_bbox: BoundingBox,
    lat_col: str = "y",
    lon_col: str = "x",
    id_col: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Return node IDs that fall into the south/north bounding boxes."""
    if id_col:
        node_ids = nodes_drive[id_col].astype(str)
    else:
        node_ids = nodes_drive.index.astype(str)

    latitudes = nodes_drive[lat_col]
    longitudes = nodes_drive[lon_col]

    south_mask = latitudes.between(south_bbox.min_lat, south_bbox.max_lat) & longitudes.between(
        south_bbox.min_lon, south_bbox.max_lon
    )
    north_mask = latitudes.between(north_bbox.min_lat, north_bbox.max_lat) & longitudes.between(
        north_bbox.min_lon, north_bbox.max_lon
    )

    south_nodes = node_ids[south_mask].tolist()
    north_nodes = node_ids[north_mask].tolist()
    return south_nodes, north_nodes


def _shortest_path_length(
    graph: nx.MultiDiGraph,
    origin: str,
    destination: str,
    weight: str,
) -> Optional[float]:
    try:
        return nx.shortest_path_length(graph, origin, destination, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def evaluate_od_impacts(
    base_graph: nx.MultiDiGraph,
    collapsed_graph: nx.MultiDiGraph,
    origins: Sequence[str],
    destinations: Sequence[str],
    length_attr: str = "length",
    time_attr: str = "Travel_Time",
) -> List[OdImpact]:
    """Compute O-D impacts by running Dijkstra on base/collapsed graphs."""
    impacts: List[OdImpact] = []
    for origin in origins:
        for destination in destinations:
            base_distance = _shortest_path_length(base_graph, origin, destination, length_attr)
            new_distance = _shortest_path_length(collapsed_graph, origin, destination, length_attr)
            base_time = _shortest_path_length(base_graph, origin, destination, time_attr)
            new_time = _shortest_path_length(collapsed_graph, origin, destination, time_attr)
            if None in (base_distance, new_distance, base_time, new_time):
                continue
            impacts.append(
                OdImpact(
                    origin=origin,
                    destination=destination,
                    base_distance=base_distance,
                    base_time=base_time,
                    new_distance=new_distance,
                    new_time=new_time,
                )
            )
    return impacts


def summarize_daily_loss(
    impacts: Iterable[OdImpact],
    daily_volume: float = 31_000,
    fuel_cost_per_mile: float = 0.25,
    time_value_per_hour: float = 28.0,
) -> dict:
    impacts_list = list(impacts)
    if not impacts_list:
        return {
            "sample_size": 0,
            "avg_delta_miles": 0.0,
            "avg_delta_minutes": 0.0,
            "daily_fuel_cost": 0.0,
            "daily_time_cost": 0.0,
            "daily_total_cost": 0.0,
        }

    avg_delta_miles = sum(impact.delta_miles for impact in impacts_list) / len(impacts_list)
    avg_delta_minutes = sum(impact.delta_minutes for impact in impacts_list) / len(impacts_list)

    daily_fuel_cost = avg_delta_miles * fuel_cost_per_mile * daily_volume
    daily_time_cost = (avg_delta_minutes / MinutesPerHour) * time_value_per_hour * daily_volume
    daily_total_cost = daily_fuel_cost + daily_time_cost

    return {
        "sample_size": len(impacts_list),
        "avg_delta_miles": avg_delta_miles,
        "avg_delta_minutes": avg_delta_minutes,
        "daily_fuel_cost": daily_fuel_cost,
        "daily_time_cost": daily_time_cost,
        "daily_total_cost": daily_total_cost,
    }
