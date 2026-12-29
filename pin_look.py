import json,numpy as np
def g(o):
    f=json.load(open(f"runs/stripe_8x4_cyl_{o}/eval.json"))["final"]; return f[[k for k in f if float(k)==8][0]]
x=g("pin"); sz=np.array(x["sz"]); se=np.array(x["sz_err"])
X,Y=np.divmod(np.arange(32),4); eta=(-1.)**(X+Y)
for nm,ph in (("site=x*Ly+y",eta),):
    m=(ph*sz).reshape(8,4)
    print(nm,"per site e-3\n",np.round(m*1e3,1),"\nerr e-3 max",se.max()*1e3)
    print("m(x) e-3",np.round(m.mean(1)*1e3,1),"err",np.round(np.sqrt((se.reshape(8,4)**2).sum(1))/4*1e3,2),"spread in column",np.round(m.std(1)*1e3,1))
print("total Sz",sz.sum()); b=g("ky2"); h=np.array(x["hole_x"]); print("hole pin",h,"sum*4",h.sum()*4,"\nhole ky2",np.array(b["hole_x"]))
m=(eta*sz).reshape(8,4).mean(1); Ef=-0.25*4*m[0]; print("field energy/N %.5f  E without field/N %.6f  ky2 %.6f"%(Ef/32,(x["E"]-Ef)/32,b["E"]/32))
# U=0 with the same field, exactly solvable
H=np.zeros((32,32))
for a in range(8):
    for c in range(4):
        i=4*a+c; H[i,4*a+(c+1)%4]-=1; H[4*a+(c+1)%4,i]-=1
        if a<7: H[i,i+4]-=1; H[i+4,i]-=1
def den(s):
    w,v=np.linalg.eigh(H+np.diag(-0.25*s*eta*(X==0)/2)); return (v[:,:14]**2).sum(1),w[14]-w[13]
u,g1=den(1); d,g2=den(-1); print("U=0 same field m(x) e-3",np.round((eta*(u-d)/2).reshape(8,4).mean(1)*1e3,1),"gap",round(g1,4),"holes",np.round(1-(u+d).reshape(8,4).mean(1),4))
