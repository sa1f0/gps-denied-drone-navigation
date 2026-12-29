"""Pixel-center transforms for overlapping, physically sized map tiles."""
import math


def axis_starts(length,tile,overlap):
    if length<=0 or tile<=0 or not 0<=overlap<1:
        raise ValueError("Positive dimensions and overlap in [0,1) required")
    tile = min(tile,length)
    if tile == length:
        return [0]
    step = max(1,int(math.floor(tile*(1-overlap))))
    starts = list(range(0,length-tile+1,step))
    if starts[-1] != length-tile:
        starts.append(length-tile)
    return starts


def metric_tile_size(geometry,width_m,height_m):
    if width_m<=0 or height_m<=0:
        raise ValueError("Tile size must be positive")
    return (min(geometry["width_px"],max(1,round(width_m/geometry["width_m"]*geometry["width_px"]))),
            min(geometry["height_px"],max(1,round(height_m/geometry["height_m"]*geometry["height_px"]))))
