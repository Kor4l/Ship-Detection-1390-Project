""" main config file """
from dataclasses import dataclass, asdict

DATA_DIR = "data/shipsnet" #folder where ship images are
OUT_DIR = "outputs" #output folder
SPLIT_FILE = "outputs/split.json" #split file
SEED = 1390
SPLIT_FRACTIONS = (0.6, 0.2, 0.2) #train/val/test
CHIP_SIZE = 80


@dataclass
class PipelineParams:
    #background removal
    use_tophat: bool = True #False=no top-hat
    se_size: int = 15 #top-hat element size
    #empty-water check
    min_tophat: float = 20.0
    tophat_percentile: float = 99.5
    #thresholding
    threshold_mode: str = "otsu"#otsu or global(global=brightness baseline)
    global_thresh: int = 150
    #opening and closing
    open_size: int = 3
    close_size: int = 3
    #decision rule
    area_min: int = 40
    area_max: int = 2500
    #strict: blob cant touch border
    #one_side: contact with at most one side allowed
    #centroid: ignore contact
    #none: no border rule
    border_mode: str = "strict"
    centroid_max_dist: float = 20.0
    #land rule(fallback)
    use_land_rule: bool = False
    min_water_frac: float = 0.5
    def to_dict(self):return asdict(self)


@dataclass
class WaterDef:
    #what counts as a water pixel
    v_max: float = 120.0
    s_max: float = 80.0
    std_max: float = 8.0
    std_window: int = 5
    def to_dict(self):return asdict(self)
