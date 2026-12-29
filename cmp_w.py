import json,numpy as np
def g(o):
    d=json.load(open(f"runs/stripe_8x4_cyl_{o}/eval.json")); f=d["final"]; return d,f[[k for k in f if float(k)==8][0]]
for o in ("ky2","walls1","ky0"):
    d,x=g(o); M=np.array(x["stag_col"]); E=np.array(x["stag_col_err"]); h=np.array(x["hole_x"]); e=np.array(x["hole_x_err"]); S=np.array(x["Sq"]).reshape(8,-1)
    print(o,"restarts",{k:v for k,v in d.items() if "restart" in k}, x.get("restarts_at"),"n",x.get("n_samples"))
    print("  end-to-end %.2f+-%.2f  corner %.2f  S(3pi/4,pi)/S(pi,pi) %.3f"%((M[0,7]+M[7,0])*500,E[0,7]*1000,M[:3,5:].mean()*1000,S[3,2]/S[4,2]))
    print("  left-right hole asymmetry",np.round((h-h[::-1])[:4],4),"err",np.round(np.hypot(e,e[::-1])[:4],4))
    p=x["pair"]; print("  vv_conn e-3"," ".join("%.2f(%.2f)"%(p[r]["vv_conn"]*1e3,p[r]["vv_conn_err"]*1e3) for r in "12345")); print("  vh_conn e-3"," ".join("%.2f(%.2f)"%(p[r]["vh_conn"]*1e3,p[r]["vh_conn_err"]*1e3) for r in "12345"))
