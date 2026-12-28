from src.data import *

set_seed()
ds = load_raw()
build_splits(ds)
