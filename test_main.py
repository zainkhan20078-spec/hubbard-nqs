# whole eval_new.py script, small sizes, interrupted after the first saved batch and started again
import sys,os,glob,json
src=open("eval_new.py").read().replace("n_chains=1024","n_chains=16").replace("n_pair=4096","n_pair=32").replace("batch=65536","batch=64")
src=src.replace("def cerr(v)","vram_gib = lambda: 0.0\ndef cerr(v)",1); R="runs/zz_test_eval"; sys.argv=["eval_new.py","--run",R,"--no_snaps","--n_final","128"]
class Stop(Exception): pass
real=os.replace
def rp(a,b):
    real(a,b)
    if "/part_" in b and b.endswith(".0.npz"): raise Stop
os.replace=rp
try: exec(compile(src,"eval_new.py","exec"),{"__name__":"__main__"}); print("NOT STOPPED")
except Stop: print("interrupted; files:",[os.path.basename(f) for f in glob.glob(R+"/part_*")],"eval.json exists:",os.path.exists(R+"/eval.json"))
os.replace=real
exec(compile(src,"eval_new.py","exec"),{"__name__":"__main__"})
d=json.load(open(R+"/eval.json"))["final"]["8"]; print("final E %.4f(%.4f)"%(d["E"],d["err"]),"restarts_at",d["restarts_at"],"left-over parts:",glob.glob(R+"/part_*"),"tmp:",glob.glob(R+"/*tmp*"))
m=os.path.getmtime(R+"/eval.json"); exec(compile(src,"eval_new.py","exec"),{"__name__":"__main__"}); print("third start skips finished work:",json.load(open(R+"/eval.json"))["final"]["8"]["E"]==d["E"])
