from __future__ import annotations

import math
import re
from typing import Iterable, List, Optional, Tuple, Dict, Any

import networkx as nx
import pandas as pd

NodeId = Any
EdgeKey = Any
BridgeEntry = Any


def _cast_index_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    target_columns = set(columns)
    if isinstance(df.index, pd.MultiIndex):
        target_levels = [i for i, name in enumerate(df.index.names) if name in target_columns]
        if target_levels:
            levels = list(df.index.levels)
            for level_idx in target_levels:
                levels[level_idx] = levels[level_idx].astype(str)
            df.index = df.index.set_levels(levels)
    elif df.index.name in target_columns:
        df.index = df.index.map(str)
    return df


def cast_drive_node_edge_types(
    nodes_drive: pd.DataFrame,
    edges_drive: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure u, v, osmid columns (and matching index levels) are strings."""
    nodes_drive = nodes_drive.copy()
    edges_drive = edges_drive.copy()

    for column in ("u", "v", "osmid"):
        if column in nodes_drive.columns:
            nodes_drive[column] = nodes_drive[column].astype(str)
        if column in edges_drive.columns:
            edges_drive[column] = edges_drive[column].astype(str)

    nodes_drive = _cast_index_columns(nodes_drive, ("u", "v", "osmid"))
    edges_drive = _cast_index_columns(edges_drive, ("u", "v", "osmid"))
    return nodes_drive, edges_drive


def _parse_speed(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple, set)):
        for item in value:
            parsed = _parse_speed(item)
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, str):
        match = re.search(r"[\d.]+", value)
        return float(match.group(0)) if match else None
    return None


def compute_travel_time(
    graph: nx.MultiDiGraph,
    length_attr: str = "length",
    speed_attr_candidates: Tuple[str, ...] = ("speed_limit", "maxspeed"),
    travel_time_attr: str = "Travel_Time",
) -> None:
    """Compute Travel_Time = Length / Speed_Limit for each edge in the graph."""
    for _, _, _, data in graph.edges(keys=True, data=True):
        length = data.get(length_attr)
        speed = None
        for attr in speed_attr_candidates:
            speed = _parse_speed(data.get(attr))
            if speed is not None:
                break
        if length is None or speed in (None, 0):
            data[travel_time_attr] = None
            continue
        try:
            data[travel_time_attr] = float(length) / float(speed)
        except (TypeError, ValueError):
            data[travel_time_attr] = None


def _normalize_bridge_entry(entry: BridgeEntry) -> Tuple[Optional[NodeId], Optional[NodeId], Optional[EdgeKey], Any]:
    if isinstance(entry, dict):
        return entry.get("u"), entry.get("v"), entry.get("key"), entry.get("osmid")
    if isinstance(entry, (list, tuple)):
        if len(entry) >= 4:
            return entry[0], entry[1], entry[2], entry[3]
        if len(entry) == 3:
            return entry[0], entry[1], entry[2], None
        if len(entry) == 2:
            return entry[0], entry[1], None, None
    return None, None, None, None


def remove_bridge_edges(
    graph: nx.MultiDiGraph,
    bridge_final: Iterable[BridgeEntry],
) -> int:
    """Remove all edges matching entries in bridge_final, handling MultiDiGraph keys."""
    removed = 0
    for entry in bridge_final:
        u, v, key, osmid = _normalize_bridge_entry(entry)
        if u is None or v is None:
            continue
        u = str(u)
        v = str(v)
        if key is not None:
            if graph.has_edge(u, v, key):
                graph.remove_edge(u, v, key)
                removed += 1
            continue
        if not graph.has_edge(u, v):
            continue
        keys_to_remove: List[EdgeKey] = []
        for k, data in graph.get_edge_data(u, v).items():
            if osmid is None:
                keys_to_remove.append(k)
            else:
                edge_osmid = data.get("osmid")
                if edge_osmid is not None and str(edge_osmid) == str(osmid):
                    keys_to_remove.append(k)
        for k in keys_to_remove:
            graph.remove_edge(u, v, k)
            removed += 1
    return removed


def audit_connected_components(
    base_graph: nx.MultiDiGraph,
    collapsed_graph: nx.MultiDiGraph,
) -> Dict[str, Any]:
    """Audit connected components and isolate growth after collapse."""
    base_undirected = base_graph.to_undirected(as_view=True)
    collapsed_undirected = collapsed_graph.to_undirected(as_view=True)

    base_components = nx.number_connected_components(base_undirected)
    collapsed_components = nx.number_connected_components(collapsed_undirected)

    base_isolates = set(nx.isolates(base_undirected))
    collapsed_isolates = set(nx.isolates(collapsed_undirected))

    new_islands: List[NodeId] = []
    if len(collapsed_isolates) > len(base_isolates):
        new_islands = sorted(collapsed_isolates - base_isolates)

    return {
        "base_components": base_components,
        "collapsed_components": collapsed_components,
        "new_islands": new_islands,
    }
