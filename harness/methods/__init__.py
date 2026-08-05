"""Method dispatch for both backbones."""
from . import tabiclv2, tabpfnv3

BACKBONES = {"tabicl_v2": tabiclv2, "tabpfn_v3": tabpfnv3}
