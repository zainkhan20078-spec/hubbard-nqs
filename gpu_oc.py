# read-only: overclock offsets as the NVIDIA driver reports them
import ctypes as C
L=C.CDLL("/usr/lib/wsl/lib/libnvidia-ml.so.1"); print("init",L.nvmlInit_v2()); h=C.c_void_p(); L.nvmlDeviceGetHandleByIndex_v2(0,C.byref(h))
for f in ("nvmlDeviceGetGpcClkVfOffset","nvmlDeviceGetMemClkVfOffset"):
    v=C.c_int(); 
    try: print(f,"rc",getattr(L,f)(h,C.byref(v)),"offset MHz",v.value)
    except AttributeError as e: print(e)
class O(C.Structure): _fields_=[("version",C.c_uint),("type",C.c_int),("pstate",C.c_int),("off",C.c_int),("mn",C.c_int),("mx",C.c_int)]
for t,n in ((0,"graphics"),(2,"memory")):
    o=O(C.sizeof(O)|(1<<24),t,0,0,0,0)
    try: print(n,"rc",L.nvmlDeviceGetClockOffsets(h,C.byref(o)),"offset",o.off,"range",o.mn,o.mx)
    except AttributeError as e: print(e)
